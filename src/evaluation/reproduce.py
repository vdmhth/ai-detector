"""Record run inputs and replay a checkpoint's evaluation.

python -m src.evaluation.reproduce CHECKPOINT [--store PATH] [--atol 1e-6] [--auroc-atol 0]

Scores must match within `atol`; decisions, counts, TPR and FPR exactly; AUROC within `auroc_atol`.
This file is left out of the source check, so a newer verifier can replay older checkpoints."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import evaluate, threshold_at_fpr


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def context(args, model):
    packages = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}
    result = {"arguments": vars(args), "python": platform.python_version(), "platform": platform.platform(),
              "packages": packages, "assignments_sha256": sha256(args.assignments),
              "configuration": {k: v for k, v in vars(model).items()
                                if isinstance(v, (str, int, float, bool, type(None)))}}
    result["environment"] = {key: os.environ.get(key) for key in
                             ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    result["initial_assets_sha256"] = {}
    for attr in ("backbone", "span_tokenizer"):
        asset = Path(getattr(model, attr, "__no_asset__"))
        if asset.is_dir():
            result["initial_assets_sha256"][attr] = {
                p.relative_to(asset).as_posix(): sha256(p) for p in sorted(asset.rglob("*")) if p.is_file()}
    if hasattr(model, "m2"):
        result["m2_configuration"] = {k: v for k, v in vars(model.m2).items()
                                      if isinstance(v, (str, int, float, bool, type(None)))}
    if args.model in ("m1", "m2", "m3_fusion"):
        store = Path(args.store or f"data/processed/logprob/{args.pair}")
        result["store_sha256"] = {p.name: sha256(p) for p in sorted(store.iterdir()) if p.is_file()}
    if args.model not in ("m0", "m0_style", "m0_tfidf_style", "m1"):
        import torch
        result["torch_runtime"] = dict(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                                      deterministic=torch.are_deterministic_algorithms_enabled())
    return result


def configure_torch(non_deterministic=False):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.use_deterministic_algorithms(not non_deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = not non_deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def prepare(model, directory, train):
    """After saving the weights: keep the ordered training rows, run context and source."""
    if not hasattr(model, "run_context"):
        return
    train.to_parquet(directory / "train.parquet", index=False)
    (directory / "run.json").write_text(json.dumps(model.run_context, indent=2), encoding="utf-8")
    write_source(directory / "source.zip")


def write_source(path):
    """Zip src/*.py, scripts/*.sh and pyproject.toml."""
    root = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder, pattern in (("src", "*.py"), ("scripts", "*.sh")):
            for p in sorted((root / folder).rglob(pattern)):
                archive.write(p, p.relative_to(root).as_posix())
        archive.write(root / "pyproject.toml", "pyproject.toml")


def finish(model, directory, parts, tau, target_fpr):
    if not hasattr(model, "run_context"):
        return
    rows = pd.concat([r for _, r in parts], ignore_index=True).copy()
    calibration = {"softmax": float(tau), "target_fpr": target_fpr}
    if getattr(model, "knn", False):
        rows["knn_score"] = [model.knn_calls[-1][t] for t in rows.text]
        val = rows[(rows.part == "val") & (rows.y == 0)]
        calibration["knn"] = threshold_at_fpr(val.knn_score, target_fpr)
    rows.to_parquet(directory / "evaluation.parquet", index=False)
    (directory / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    inventory = {p.relative_to(directory).as_posix(): sha256(p)
                 for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "sha256.json"}
    (directory / "sha256.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")


def verify(directory, store=None, atol=1e-6, auroc_atol=0.0):
    from ..models.checkpoint import load
    directory = Path(directory)
    inventory = json.loads((directory / "sha256.json").read_text(encoding="utf-8"))
    for name, expected in inventory.items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Artifact changed: {name}")
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if "torch_runtime" in run:
        configure_torch(run["arguments"].get("non_deterministic", False))
    if "store_sha256" in run:
        if store is None:
            raise ValueError("Replay requires --store matching the recorded feature store")
        for name, expected in run["store_sha256"].items():
            if sha256(Path(store) / name) != expected:
                raise ValueError(f"Feature store changed: {name}")
    root = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(directory / "source.zip") as archive:
        for name in archive.namelist():
            if name == "src/evaluation/reproduce.py":
                continue
            if name.startswith("src/") and (root / name).read_bytes() != archive.read(name):
                raise ValueError(f"Source changed: {name}; replay with the captured source")
    model = load(directory, store_dir=store)
    rows = pd.read_parquet(directory / "evaluation.parquet")
    calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    report = []
    for column, method, key in [("score", model.score, "softmax")] + (
            [("knn_score", model.score_knn, "knn")] if "knn_score" in rows else []):
        val = rows[(rows.part == "val") & (rows.y == 0)]
        if threshold_at_fpr(val[column], calibration["target_fpr"]) != calibration[key]:
            raise AssertionError(f"Stored threshold does not match validation humans: {key}")
        for part, subset in rows.groupby("part", sort=False):
            actual = method(subset.text)
            expected = subset[column].to_numpy()
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
            tau = calibration[key]
            np.testing.assert_array_equal(actual > tau, expected > tau)
            groups = [("all", np.ones(len(subset), dtype=bool))]
            groups += [(family, ((subset.y == 0) | (subset.family == family)).to_numpy())
                       for family in sorted(subset.loc[subset.y == 1, "family"].unique())]
            for family, mask in groups:
                measured = evaluate(subset.y.to_numpy()[mask], actual[mask], tau)
                reference = evaluate(subset.y.to_numpy()[mask], expected[mask], tau)
                same = all(measured[k] == reference[k] for k in measured if k != "auroc") and (
                    measured["auroc"] == reference["auroc"] or abs(measured["auroc"] - reference["auroc"]) <= auroc_atol)
                if not same:
                    raise AssertionError(f"Metrics differ: {key}/{part}/{family}: {measured} != {reference}")
                report.append(dict(method=key, part=part, family=family, **measured))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--store")
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--auroc-atol", type=float, default=0.0)
    args = parser.parse_args()
    result = verify(args.checkpoint, args.store, args.atol, args.auroc_atol)
    print(json.dumps({"verified": True, "results": result}, indent=2))


if __name__ == "__main__":
    main()
