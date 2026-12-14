"""Score a new part with a saved checkpoint and its frozen thresholds (no training).

python -m src.evaluation.score CHECKPOINT OUT --part test_C [--scenario S1] [--fold F] [--store PATH] [--atol 1e-6]

The stored val rows are replayed first and must match within `atol`. M3 must score in fp32 (see rescore).
Writes OUT/scores.parquet (no text) and OUT/score.json (metrics overall and per AI family, thresholds, replay)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..splits.load import load_split, load_texts, read_assignments
from .metrics import evaluate
from .reproduce import configure_torch, sha256


def load_checked(directory, store=None):
    """Load a checkpoint after checking its sha256 inventory."""
    from ..models.checkpoint import load
    directory = Path(directory)
    inventory = json.loads((directory / "sha256.json").read_text(encoding="utf-8"))
    for name, expected in inventory.items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Artifact changed: {name}")
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if "torch_runtime" in run:
        configure_torch(run["arguments"].get("non_deterministic", False))
    model = load(directory, store_dir=store)
    if getattr(model, "inference_precision", "fp32") != "fp32":
        raise ValueError("M3 checkpoint scores in BF16: rescore it to FP32 first (src.evaluation.rescore)")
    return model


def score_part(directory, part, scenario="S1", fold=None, store=None, atol=1e-6, assignments=None, texts=None):
    """-> (scored rows of the part, report)"""
    directory = Path(directory)
    model = load_checked(directory, store)
    calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    stored = pd.read_parquet(directory / "evaluation.parquet")
    methods = [("softmax", "score", model.score)]
    if "knn_score" in stored:
        methods.append(("knn", "knn_score", model.score_knn))
    val = stored[stored["part"] == "val"]
    replay = {}
    for key, column, method in methods:
        replay[key] = float(np.abs(method(val["text"]) - val[column].to_numpy()).max())
        if replay[key] > atol:
            raise AssertionError(f"Replay on val failed for {key}: max |score change| {replay[key]:.2e} > {atol}")
    if assignments is None:
        assignments, texts = read_assignments(), load_texts()
    rows = load_split(assignments, texts, scenario, part, fold)
    if rows.empty:
        raise ValueError(f"No rows for {scenario}/{part}" + (f"/{fold}" if fold is not None else ""))
    scored = rows.drop(columns="text")
    results = []
    for key, column, method in methods:
        scored[column] = method(rows["text"])
        tau = calibration[key]
        y, scores = scored["y"].to_numpy(), scored[column].to_numpy()
        groups = [("all", np.ones(len(scored), dtype=bool))]
        groups += [(family, ((scored["y"] == 0) | (scored["family"] == family)).to_numpy())
                   for family in sorted(scored.loc[scored["y"] == 1, "family"].unique())]
        results += [dict(method=key, part=part, family=family, **evaluate(y[mask], scores[mask], tau))
                    for family, mask in groups]
    report = dict(checkpoint=directory.name, scenario=scenario, part=part, fold=fold, calibration=calibration,
                  replay_max_abs_change=replay, atol=atol, results=results)
    return scored, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--part", required=True)
    parser.add_argument("--scenario", default="S1")
    parser.add_argument("--fold")
    parser.add_argument("--store")
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new output directory")
    scored, report = score_part(args.checkpoint, args.part, args.scenario, args.fold, args.store, args.atol)
    out.mkdir(parents=True)
    scored.to_parquet(out / "scores.parquet", index=False)
    (out / "score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"} | {
        "results_all": [r for r in report["results"] if r["family"] == "all"]}, indent=2))


if __name__ == "__main__":
    main()
