"""Export the embeddings and kNN index of an M3 checkpoint for TFIA.

python -m src.evaluation.embed CHECKPOINT OUT.npz [--parts val test_A test_B] [--scenario S1] [--store PATH] [--atol 1e-4]

The val kNN scores are replayed first (within `atol`). OUT.npz: `<part>/z`, `<part>/table|id|y|family` per part,
and the checkpoint's `index`, `index_y`, `k`."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..splits.load import load_split, load_texts, read_assignments
from .score import load_checked


def embed_parts(directory, parts=("val", "test_A", "test_B"), scenario="S1", fold=None, store=None, atol=1e-4,
                assignments=None, texts=None):
    """-> (arrays for the npz, report)"""
    from ..models.deberta import knn_scores
    directory = Path(directory)
    model = load_checked(directory, store)
    if not getattr(model, "knn", False):
        raise ValueError("Checkpoint has no kNN index (train M3 with --knn)")
    stored = pd.read_parquet(directory / "evaluation.parquet")
    val = stored[stored["part"] == "val"]
    z_val = model.embeddings(model.load(list(val["text"])))
    change = float(np.abs(knn_scores(z_val, model.index, model.index_y, model.k) - val["knn_score"].to_numpy()).max())
    if change > atol:
        raise AssertionError(f"Replay on val failed for knn: max |score change| {change:.2e} > {atol}")
    if assignments is None:
        assignments, texts = read_assignments(), load_texts()
    arrays = {"index": np.asarray(model.index, np.float32), "index_y": np.asarray(model.index_y), "k": np.int64(model.k)}
    counts = {}
    for part in parts:
        rows = load_split(assignments, texts, scenario, part, fold)
        if rows.empty:
            raise ValueError(f"No rows for {scenario}/{part}" + (f"/{fold}" if fold is not None else ""))
        arrays[f"{part}/z"] = model.embeddings(model.load(list(rows["text"])))
        for column in ("table", "id", "family"):
            arrays[f"{part}/{column}"] = np.array(rows[column].astype(str).tolist(), dtype=str)
        arrays[f"{part}/y"] = rows["y"].to_numpy(np.int8)
        counts[part] = len(rows)
    report = dict(checkpoint=directory.name, scenario=scenario, fold=fold, k=int(model.k), index_size=len(model.index),
                  dim=int(arrays["index"].shape[1]), parts=counts, replay_max_abs_change_knn=change, atol=atol)
    return arrays, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--parts", nargs="+", default=["val", "test_A", "test_B"])
    parser.add_argument("--scenario", default="S1")
    parser.add_argument("--fold")
    parser.add_argument("--store")
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new output file")
    arrays, report = embed_parts(args.checkpoint, args.parts, args.scenario, args.fold, args.store, args.atol)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
