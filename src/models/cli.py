"""Log-prob features (GPU; run from the repo root):

    python -m src.models pairs                       compare scorer pairs as Binoculars on S1 val
    python -m src.models extract --pair falcon3_1b   cache features of every essay in assignments.parquet

Essays are cut to the head + tail span first. The store is keyed by text, so a rerun only scores new essays."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..splits.load import load_split, load_texts, read_assignments
from .assets import resolve

# observer (base), performer (instruct); developers outside the generator families
PAIRS = {
    "falcon_7b": ("tiiuae/falcon-7b", "tiiuae/falcon-7b-instruct"),        # reference (Binoculars paper)
    "falcon3_1b": ("tiiuae/Falcon3-1B-Base", "tiiuae/Falcon3-1B-Instruct"),
    "smollm2_1.7b": ("HuggingFaceTB/SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    "olmo2_1b": ("allenai/OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B-Instruct"),
}


def parser():
    root = argparse.ArgumentParser(description="Log-prob features from a pair of scoring LMs")
    commands = root.add_subparsers(dest="command", required=True)
    pairs = commands.add_parser("pairs", help="Binoculars of each pair on S1 val → data/eda/s1_scorer_pairs_val.csv")
    pairs.add_argument("--pairs", nargs="+", default=list(PAIRS), choices=list(PAIRS))
    extract = commands.add_parser("extract", help="features of every essay → data/processed/logprob/<pair>/")
    extract.add_argument("--pair", default="falcon3_1b", choices=list(PAIRS))
    for command in (pairs, extract):
        command.add_argument("--span-tokenizer", default="microsoft/deberta-v3-base")
        command.add_argument("--batch-size", type=int, default=16)
    return root


def spans(assignments, texts, tokenizer_id):
    """-> ({(table, id): text key}, {text key: span})"""
    from transformers import AutoTokenizer
    from .logprob import text_key
    from .span import head_tail
    tokenizer = AutoTokenizer.from_pretrained(resolve(tokenizer_id))
    keys, out = {}, {}
    for table, id_ in assignments[["table", "id"]].drop_duplicates().itertuples(index=False):
        text = texts[(table, id_)]
        keys[(table, id_)] = key = text_key(text)
        out.setdefault(key, head_tail(text, tokenizer))
    return keys, out


def run_pairs(args, assignments, texts):
    import torch
    from ..evaluation.metrics import evaluate, threshold_at_fpr
    from .logprob import Scorer
    keys, span = spans(assignments, texts, args.span_tokenizer)
    val = load_split(assignments, texts, "S1", "val")
    val_spans = [span[keys[ti]] for ti in zip(val["table"], val["id"])]
    rows = []
    for name in args.pairs:
        scorer = Scorer(*map(resolve, PAIRS[name]))
        t = time.time()
        scores = np.concatenate([scorer(val_spans[i:i + args.batch_size])[1]
                                 for i in range(0, len(val_spans), args.batch_size)])
        ai = -scores
        rows.append({"pair": name, **evaluate(val["y"], ai, threshold_at_fpr(ai[val["y"] == 0])),
                     "essays_per_s": len(val) / (time.time() - t)})
        print(rows[-1], flush=True)
        del scorer
        torch.cuda.empty_cache()
    Path("data/eda").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).set_index("pair").to_csv("data/eda/s1_scorer_pairs_val.csv")


def run_extract(args, assignments, texts):
    from .logprob import FEATURES, Scorer, extract
    from .span import HEAD, TAIL
    _, span = spans(assignments, texts, args.span_tokenizer)
    observer, performer = PAIRS[args.pair]
    store = Path("data/processed/logprob") / args.pair
    meta = {"observer": observer, "performer": performer, "span_tokenizer": args.span_tokenizer, "head": HEAD,
            "tail": TAIL, "features": list(FEATURES)}
    t = time.time()
    n = extract(Scorer(resolve(observer), resolve(performer)), span, store, meta, batch_size=args.batch_size)
    print(f"{n:,} new essays scored in {time.time() - t:.0f} s -> {store} ({len(span):,} essays in assignments)")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        assignments, texts = read_assignments(), load_texts()
        {"pairs": run_pairs, "extract": run_extract}[args.command](args, assignments, texts)
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
