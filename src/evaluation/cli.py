"""python -m src.evaluation {s1,s3} --model MODEL [--seed N] [options]

Writes data/results/<S>_<model>.json and data/results/scores/<S>_<model>.parquet; with --knn (M3) also the kNN
variant of the same training. M0 runs on CPU, M2-M4 need a GPU."""

import argparse
import json
import sys
from pathlib import Path

from ..io import write_json
from ..models.tfidf import M0, M0Style, M0TfidfStyle
from ..preprocessing.typos import TYPO_RATE
from ..splits.load import load_texts, read_assignments
from .drift import run_s1
from .lofo import run_s3

M0_MODELS = {"m0": M0, "m0_style": M0Style, "m0_tfidf_style": M0TfidfStyle}
MODELS = [*M0_MODELS, "m1", "m2", "m3_text", "m3_fusion", "m4"]
USES_STORE = {"m1", "m2", "m3_fusion"}   # no log-prob features for the typo copies
RUNNERS = {"s1": run_s1, "s3": run_s3}


def parser():
    root = argparse.ArgumentParser(description="Run a model through a scenario and write metrics + scores")
    commands = root.add_subparsers(dest="command", required=True)
    for name, help_text in (("s1", "RQ1 forward drift: DAIGT train → Test A / Test B"),
                            ("s3", "RQ2 LOFO: one fit per held-out generator, plus fold all → unseen generators")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--model", choices=MODELS, default="m0")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--backbone", default="microsoft/deberta-v3-base", help="DeBERTa-v3 id or local dir")
        command.add_argument("--m4-backbone", default="HuggingFaceTB/SmolLM2-1.7B", help="LLM id or local dir (M4)")
        command.add_argument("--pair", default="falcon3_1b", help="scorer pair of the log-prob store (M1, M2, M3 fusion)")
        command.add_argument("--store", help="log-prob store dir (default data/processed/logprob/<pair>)")
        command.add_argument("--supcon", choices=["none", "binary", "source"], default="none", help="M3 loss")
        command.add_argument("--knn", action="store_true", help="M3: also write the kNN-inference variant")
        command.add_argument("--epochs", type=int, help="override the model's default number of epochs")
        command.add_argument("--batch-size", type=int, help="override the model's default batch size")
        command.add_argument("--assignments", default="data/processed/assignments.parquet")
        command.add_argument("--output-dir", default="data/results")
    return root


def build(args):
    if args.model in M0_MODELS:
        return M0_MODELS[args.model]()
    from ..models.assets import resolve
    backbone, m4_backbone = resolve(args.backbone), resolve(args.m4_backbone)
    store = args.store or f"data/processed/logprob/{args.pair}"
    extra = {k: v for k, v in (("epochs", args.epochs), ("batch_size", args.batch_size)) if v is not None}
    if args.model == "m1":
        from ..models.binoculars import M1
        return M1(store, args.pair)
    if args.model == "m2":
        from ..models.logprob_cnn import M2
        return M2(store, args.pair, seed=args.seed, **extra)
    if args.model in ("m3_text", "m3_fusion"):
        from ..models.deberta import M3Fusion, M3Text
        options = dict(supcon=args.supcon, knn=args.knn, seed=args.seed, **extra)
        return (M3Text(backbone, **options) if args.model == "m3_text"
                else M3Fusion(backbone, store, args.pair, **options))
    from ..models.llm_lora import M4
    return M4(m4_backbone, backbone, seed=args.seed, **extra)


def write(output, scenario, metrics, scores):
    stem = f"{scenario.upper()}_{metrics['model']}"
    write_json(output / f"{stem}.json", metrics, overwrite=True)
    (output / "scores").mkdir(parents=True, exist_ok=True)
    scores.to_parquet(output / "scores" / f"{stem}.parquet", index=False)
    print(f"-> {output / stem}.json")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        model = build(args)
        run = RUNNERS[args.command]
        assignments, texts = read_assignments(args.assignments), load_texts()
        typo_rate = None if args.model in USES_STORE else TYPO_RATE
        metrics, scores = run(model, assignments, texts, typo_rate=typo_rate)
        output = Path(args.output_dir)
        write(output, args.command, metrics, scores)
        print(json.dumps(metrics, indent=2))
        if getattr(model, "knn", False):
            from ..models.deberta import KnnView
            metrics, scores = run(KnnView(model), assignments, texts, typo_rate=typo_rate)
            metrics["k"] = model.k_history
            write(output, args.command, metrics, scores)
            print(json.dumps(metrics, indent=2))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
