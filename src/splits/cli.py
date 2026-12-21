"""python -m src.splits pools | prepare-daigt | make-splits"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from ..io import read_jsonl, write_json, write_jsonl
from .assign import check, make_s1, make_s3, make_s4, make_s5
from .daigt import assign_parts, clean_daigt, remove_overlap
from .pools import assign_pools


def parser():
    root = argparse.ArgumentParser(description="Human pools, DAIGT preparation and split assignments")
    commands = root.add_subparsers(dest="command", required=True)
    pools = commands.add_parser("pools", help="Assign cleaned PERSUADE essays to pools A (val/test), C, D")
    pools.add_argument("--human", default="data/interim/clean/human.jsonl")
    pools.add_argument("--fact-sheets", default="data/external/fact_sheets.json")
    pools.add_argument("--output", default="data/processed/pools.jsonl")
    daigt = commands.add_parser("prepare-daigt", help="Clean DAIGT V2, remove pool A overlap, split its AI rows")
    daigt.add_argument("--daigt", default="data/external/daigt.csv")
    daigt.add_argument("--human", default="data/interim/clean/human.jsonl")
    daigt.add_argument("--pools", default="data/processed/pools.jsonl")
    daigt.add_argument("--output-dir", default="data/interim/daigt")
    splits = commands.add_parser("make-splits", help="Write the S1, S3 (LOFO), S4 / S4C (cross-prompt), S5 (new prompts + new family) assignments with leakage checks")
    splits.add_argument("--pools", default="data/processed/pools.jsonl")
    splits.add_argument("--human", default="data/interim/clean/human.jsonl")
    splits.add_argument("--daigt", default="data/interim/daigt/daigt.jsonl")
    splits.add_argument("--ai", default="data/interim/clean/ai.jsonl")
    splits.add_argument("--output", default="data/processed/assignments.parquet")
    for command in (pools, daigt, splits):
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--overwrite", action="store_true")
    return root


def run_pools(args):
    sheets = json.loads(Path(args.fact_sheets).read_text(encoding="utf-8"))["sheets"]
    fact_ids = {essay_id for sheet in sheets.values() for essay_id in sheet["essay_ids"]}
    rows = assign_pools(read_jsonl(args.human), fact_ids, seed=args.seed)
    write_jsonl(args.output, rows, overwrite=args.overwrite)
    counts = Counter(f"{r['pool']}/{r['part']}" if r["part"] else str(r["pool"]) for r in rows)
    return {"pools": dict(sorted(counts.items())), "reasons": dict(Counter(r["reason"] for r in rows if r["reason"]))}


def run_daigt(args):
    human = {r["id"]: r for r in read_jsonl(args.human)}
    pool_a = {r["id"]: human[r["id"]]["text"] for r in read_jsonl(args.pools) if r["pool"] == "A"}
    rows = clean_daigt(pd.read_csv(args.daigt))
    log = remove_overlap(rows, pool_a)
    assign_parts(rows, seed=args.seed)
    output = Path(args.output_dir)
    write_jsonl(output / "daigt.jsonl", rows, overwrite=args.overwrite)
    pd.DataFrame(log, columns=["id", "label", "source", "pool_a_id", "jaccard", "kind"]).to_csv(
        output / "removed_overlap.csv", index=False)
    result = {"rows": len(rows), "dropped": dict(Counter(x for r in rows for x in r["drop_reasons"])),
              "overlap_pool_a": dict(Counter(f"{e['label']}/{e['kind']}" for e in log)),
              "pool_a_matched": len({e["pool_a_id"] for e in log}), "pool_a_size": len(pool_a),
              "parts": dict(sorted(Counter(f"{r['label']}/{r['part']}" for r in rows).items(), key=str))}
    write_json(output / "summary.json", result, overwrite=True)
    return result


def run_splits(args):
    pools = read_jsonl(args.pools)
    human = {r["id"]: r["text"] for r in read_jsonl(args.human)}
    daigt, ai = read_jsonl(args.daigt), read_jsonl(args.ai)
    assignments = (make_s1(pools, daigt, ai) + make_s3(pools, ai, seed=args.seed) + make_s4(pools, ai, seed=args.seed)
                   + make_s4(pools, ai, seed=args.seed, control=True) + make_s5(pools, ai, seed=args.seed))
    texts = {**{("human", k): v for k, v in human.items()}, **{("daigt", r["id"]): r["text"] for r in daigt},
             **{("ai", r["id"]): r["text"] for r in ai}}
    warnings = check(assignments, texts)
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise ValueError(f"{output} exists; use --overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(assignments).to_parquet(output, index=False)
    counts = Counter((a["scenario"], a["fold"] or "-", a["part"], a["family"]) for a in assignments)
    return {"warnings": warnings,
            "counts": {"/".join(k): n for k, n in sorted(counts.items(), key=lambda kv: tuple(map(str, kv[0])))}}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        run = {"pools": run_pools, "prepare-daigt": run_daigt, "make-splits": run_splits}[args.command]
        print(json.dumps(run(args), ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
