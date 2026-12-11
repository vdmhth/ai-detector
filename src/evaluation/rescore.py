"""Rebuild an M3 checkpoint's inference artifacts at another precision (default fp32); weights are unchanged.

python -m src.evaluation.rescore CHECKPOINT OUT [--store PATH] [--precision fp32]

bf16 scores are not reproducible across processes. Recomputes the kNN index, K, every stored score and the
thresholds as the scenario runner does; the old source.zip is kept as source_train.zip, results in rescore.json."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import evaluate, threshold_at_fpr
from .reproduce import configure_torch, sha256, write_source


def metrics(rows, column, tau):
    """Per part: all essays and each AI family against the part's humans."""
    out = []
    for part, subset in rows.groupby("part", sort=False):
        y, scores = subset["y"].to_numpy(), subset[column].to_numpy()
        groups = [("all", np.ones(len(subset), dtype=bool))]
        groups += [(family, ((subset["y"] == 0) | (subset["family"] == family)).to_numpy())
                   for family in sorted(subset.loc[subset["y"] == 1, "family"].unique())]
        out += [dict(part=part, family=family, **evaluate(y[mask], scores[mask], tau)) for family, mask in groups]
    return out


def rescore(directory, out, store=None, precision="fp32"):
    import torch
    from ..models.checkpoint import load
    directory, out = Path(directory), Path(out)
    if out.exists():
        raise ValueError(f"{out} exists; choose a new output directory")
    inventory = json.loads((directory / "sha256.json").read_text(encoding="utf-8"))
    for name, expected in inventory.items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Artifact changed: {name}")
    shutil.copytree(directory, out)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    configure_torch(run["arguments"].get("non_deterministic", False))
    model = load(out, store_dir=store)
    if not hasattr(model, "inference_precision"):
        raise ValueError("rescore supports M3 checkpoints only")
    before = dict(inference_precision=model.inference_precision, k=getattr(model, "k", None),
                  calibration=json.loads((out / "calibration.json").read_text(encoding="utf-8")))
    model.inference_precision = precision
    rows = pd.read_parquet(out / "evaluation.parquet")
    target = before["calibration"]["target_fpr"]
    state = torch.load(out / "detector.pt", map_location="cpu", weights_only=True)
    if model.knn:
        train = pd.read_parquet(out / "train.parquet")
        index_y = train["y"].to_numpy()
        if not np.array_equal(index_y, state["knn_labels"].numpy()):
            raise ValueError("train.parquet does not match the stored kNN labels")
        model.index, model.index_y, model.k = model.embeddings(model.load(list(train["text"]))), index_y, None
        model.knn_calls, model.k_history = [{}], []
        model.select(rows[rows["part"] == "val"])
        state["knn_index"] = torch.from_numpy(model.index)
    old = before["inference_precision"]
    rows = rows.rename(columns={c: f"{c}_{old}" for c in ("score", "knn_score") if c in rows})
    for part, subset in rows.groupby("part", sort=False):
        rows.loc[subset.index, "score"] = model.score(subset["text"])
        if model.knn:
            rows.loc[subset.index, "knn_score"] = [model.knn_calls[-1][t] for t in subset["text"]]
    val_humans = rows[(rows["part"] == "val") & (rows["y"] == 0)]
    calibration = {"softmax": float(threshold_at_fpr(val_humans["score"], target)), "target_fpr": target}
    methods = [("softmax", "score")]
    if model.knn:
        calibration["knn"] = float(threshold_at_fpr(val_humans["knn_score"], target))
        methods.append(("knn", "knn_score"))
    report = dict(precision=precision, before=before, k=getattr(model, "k", None), calibration=calibration,
                  max_abs_score_change={key: float((rows[column] - rows[f"{column}_{old}"]).abs().max())
                                        for key, column in methods},
                  results={key: metrics(rows, column, calibration[key]) for key, column in methods},
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  torch=torch.__version__)
    rows.to_parquet(out / "evaluation.parquet", index=False)
    (out / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    torch.save(state, out / "detector.pt")
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    meta["inference_precision"] = precision
    if model.knn:
        meta["k"] = model.k
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out / "source.zip").rename(out / "source_train.zip")
    write_source(out / "source.zip")
    (out / "rescore.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    inventory = {p.relative_to(out).as_posix(): sha256(p)
                 for p in sorted(out.rglob("*")) if p.is_file() and p.name != "sha256.json"}
    (out / "sha256.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--store")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()
    report = rescore(args.checkpoint, args.out, args.store, args.precision)
    summary = {key: [r for r in rows if r["family"] == "all"] for key, rows in report["results"].items()}
    print(json.dumps({"out": args.out, "k": report["k"], "calibration": report["calibration"],
                      "before": report["before"], "max_abs_score_change": report["max_abs_score_change"],
                      "results_all": summary}, indent=2))


if __name__ == "__main__":
    main()
