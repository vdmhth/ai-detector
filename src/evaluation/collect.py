"""Copy a Kaggle export zip into the repo, all or nothing; existing identical files are skipped.

python -m src.evaluation.collect ZIP [--root .]

Destinations by top folder in the zip:
  S2/ S3/ S4/ S4C/ S5/<job>/    -> data/results/<scenario>/<job>/
  S1/<run>/                     -> data/results/S1/<checkpoint>/ (S1_supcon/ for SupCon runs), as an S1 export
  test_C/ test_W/<checkpoint>/  -> data/results/S1/<checkpoint>/<part>/
  tfia/ tfia_s3/                -> data/results/<folder>/
  logprob/<pair>/               -> data/processed/logprob/<pair>/ (meta.json must match)
  anything else                 -> data/results/kaggle/<zip name>/
The report lists unfinished jobs, runs without a replay report and Test C / test_W thresholds vs the S1 export."""

import argparse
import io
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd

JOIN = ["part", "table", "id"]
FOLD_SCENARIOS = ("S2", "S3", "S4", "S4C", "S5")
RUN_PREFIX = {"S2": "S3"}                            # S2 jobs retrain S3 fold `all`


def _s1_export(members):
    """Files of one S1 run ({path: bytes}) -> (checkpoint name, files of an S1 export)"""
    runs = {name: json.loads(data) for name, data in members.items() if re.fullmatch(r"S1_[^/]+\.json", name)}
    softmax = [name for name, run in runs.items() if "_knn_" not in run["model"]]
    knn = [name for name, run in runs.items() if "_knn_" in run["model"]]
    if len(softmax) != 1 or len(knn) > 1:
        raise ValueError(f"expected one softmax and at most one kNN result, found {sorted(runs)}")
    run = runs[softmax[0]]
    scores = pd.read_parquet(io.BytesIO(members[f"scores/{Path(softmax[0]).stem}.parquet"]))
    calibration = {"softmax": run["tau"], "target_fpr": run["target_fpr"]}
    if knn:
        knn_scores = pd.read_parquet(io.BytesIO(members[f"scores/{Path(knn[0]).stem}.parquet"]))
        merged = scores.merge(knn_scores[JOIN + ["score"]].rename(columns={"score": "knn_score"}), on=JOIN,
                              how="left", validate="1:1")
        if len(knn_scores) != len(scores) or merged["knn_score"].isna().any():
            raise ValueError(f"{run['model']}: softmax and kNN results cover different essays")
        scores, calibration["knn"] = merged, runs[knn[0]]["tau"]
    buffer = io.BytesIO()
    scores.to_parquet(buffer, index=False)
    files = {"scores.parquet": buffer.getvalue(), "calibration.json": json.dumps(calibration, indent=2).encode()}
    files.update({name: members[name] for name in ("replay.json", "run.json") if name in members})
    return run["model"], files


def plan(zip_path, root="."):
    """-> {destination: bytes}; nothing is written."""
    root, stem = Path(root), Path(zip_path).stem
    files, supcon = {}, {}
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if name.endswith("/"):
                continue
            parts = PurePosixPath(name).parts
            if name.startswith("/") or ".." in parts or ":" in name:
                raise ValueError(f"unsafe path in the archive: {name}")
            data, top = archive.read(name), parts[0]
            if top == "S1" and len(parts) > 2:
                supcon.setdefault(parts[1], {})["/".join(parts[2:])] = data
                continue
            if top in FOLD_SCENARIOS and len(parts) > 2:
                destination = root / "data/results" / top / Path(*parts[1:])
            elif top in ("test_C", "test_W") and len(parts) > 2:
                destination = root / "data/results/S1" / parts[1] / top / Path(*parts[2:])
            elif top in ("tfia", "tfia_s3") and len(parts) > 1:
                destination = root / "data/results" / top / Path(*parts[1:])
            elif top == "logprob" and len(parts) > 2:
                destination = root / "data/processed/logprob" / Path(*parts[1:])
            else:
                destination = root / "data/results/kaggle" / stem / Path(*parts)
            files[destination] = data
    for members in supcon.values():
        checkpoint, export = _s1_export(members)
        folder = "S1_supcon" if "_supcon-" in checkpoint else "S1"
        files.update({root / "data/results" / folder / checkpoint / name: data for name, data in export.items()})
    return files


def checks(files, root="."):
    """Unfinished jobs, runs without a replay report, Test C / test_W thresholds vs the S1 export."""
    root = Path(root)
    out = {"jobs_not_ok": [], "s3_runs_without_replay": [], "test_C_tau": []}
    for path, data in files.items():
        if path.name == "jobs.csv":
            jobs = pd.read_csv(io.BytesIO(data))
            name = jobs.columns[0]                       # `job` or `checkpoint`
            out["jobs_not_ok"] += jobs.loc[~jobs["status"].isin(["OK", "done earlier"]), [name, "status"]].values.tolist()
    for path in files:
        scenario = path.parent.parent.name
        if (scenario in FOLD_SCENARIOS and path.parent.parent.parent == root / "data/results"
                and re.fullmatch(rf"{RUN_PREFIX.get(scenario, scenario)}_.+\.json", path.name)):
            if not any(p.parent == path.parent and p.name.startswith("replay_") and files[p] for p in files):
                out["s3_runs_without_replay"].append(path.parent.name)
        if path.name == "score.json" and path.parent.name in ("test_C", "test_W"):
            stored = path.parent.parent / "calibration.json"
            tau = json.loads(files[path])["calibration"]
            row = {"checkpoint": path.parent.parent.name, "part": path.parent.name,
                   **{f"tau_{k}": tau[k] for k in ("softmax", "knn") if k in tau}}
            if stored in files or stored.exists():   # may come in the same zip
                s1 = json.loads(files[stored] if stored in files else stored.read_text(encoding="utf-8"))
                row["max_abs_diff_vs_S1"] = max(abs(tau[k] - s1[k]) for k in ("softmax", "knn") if k in tau and k in s1)
            out["test_C_tau"].append(row)
    out["s3_runs_without_replay"] = sorted(set(out["s3_runs_without_replay"]))
    return out


def collect(zip_path, root="."):
    """-> (written paths, number unchanged, checks)"""
    files = plan(zip_path, root)
    conflicts = [str(p) for p, data in files.items() if p.exists() and p.read_bytes() != data]
    if conflicts:
        raise FileExistsError(f"{len(conflicts)} files exist with other content, e.g. {conflicts[0]}; nothing written")
    written = [p for p in files if not p.exists()]
    for path in written:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[path])
    return written, len(files) - len(written), checks(files, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zip")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    written, unchanged, report = collect(args.zip, args.root)
    print(json.dumps({"written": len(written), "unchanged": unchanged, **report}, indent=2, default=str))


if __name__ == "__main__":
    main()
