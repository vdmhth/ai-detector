"""python -m src.preprocessing clean"""

import argparse
import json
import sys
from pathlib import Path

from ..io import load_context, read_jsonl, write_jsonl
from .clean import clean_ai, clean_human, clean_text, final_records, summary


def parser():
    root = argparse.ArgumentParser(description="Raw human/AI essays → cleaned essays")
    commands = root.add_subparsers(dest="command", required=True)
    clean = commands.add_parser("clean", help="Normalize, strip artifacts and letter frames, flag broken outputs")
    clean.add_argument("--context", default="data/external/context.json", help="Human essays (generation prepare-context)")
    clean.add_argument("--raw", default="data/generated", help="Folder of raw AI records, one <alias>.jsonl per model")
    clean.add_argument("--output-dir", default="data/interim/clean")
    clean.add_argument("--overwrite", action="store_true")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        essays = load_context(args.context)["essays"]
        raw = [row for path in sorted(Path(args.raw).glob("*.jsonl")) for row in read_jsonl(path)]
        records = final_records(raw)
        cleaned = [clean_text(essay["text"]) for essay in essays] + [clean_text(r["raw_text"] or "") for r in records]
        output = Path(args.output_dir)
        human = [clean_human(essay, *pair) for essay, pair in zip(essays, cleaned)]
        ai = [clean_ai(record, *pair) for record, pair in zip(records, cleaned[len(essays):])]
        write_jsonl(output / "human.jsonl", human, overwrite=args.overwrite)
        write_jsonl(output / "ai.jsonl", ai, overwrite=args.overwrite)
        print(json.dumps(summary(human + ai), ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
