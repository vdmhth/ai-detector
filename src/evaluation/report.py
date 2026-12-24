"""S1 report tables: TPR with bootstrap CIs on Test A (also on-topic and prompt-balanced), Test B and the typo copies,
and the Test A -> Test B drop. Test C pairs each old-model essay with the main-model essay of the same job.

An essay's hit is the share of seeds that flag it (each seed with its own val threshold). Each set is resampled
with a seed derived from its name, so two models scored on the same essays are paired."""

import json
import re
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import difference_ci, hits_ci, verdict

H1A_DROP = 0.20  # fixed before the runs
DROPS = (("Test A", "Test B"), ("Test A on-topic", "Test B"), ("Test A prompt-balanced", "Test B prompt-balanced"))
H1B_BANDS = ((0, 300, "≤ 300"), (300, 500, "325–500"), (500, np.inf, "≥ 525"))  # target words, multiples of 25


METHODS = (("softmax", "score"), ("knn", "knn_score"))


def _model_name(checkpoint):
    """Checkpoint folder -> model name without seed, backbone and scorer pair."""
    return re.sub(r"_s\d+$", "", checkpoint).replace("_deberta-v3-base", "").replace("_olmo2_1b", "")


def s1_exports(folder):
    """S1 exports in `folder` -> ({model: [(scores, tau)]}, {model: [replay rows]}), one entry per seed."""
    runs, replays = defaultdict(list), defaultdict(list)
    for checkpoint in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        base = _model_name(checkpoint.name)
        scores = pd.read_parquet(checkpoint / "scores.parquet")
        calibration = json.loads((checkpoint / "calibration.json").read_text(encoding="utf-8"))
        results = pd.DataFrame(json.loads((checkpoint / "replay.json").read_text(encoding="utf-8"))["results"])
        for method, column in METHODS:
            if method in calibration:
                model = base if method == "softmax" else f"{base}_knn"
                runs[model].append((scores.assign(score=scores[column]), calibration[method]))
                replays[model].append(results[results["method"] == method].assign(checkpoint=checkpoint.name))
    return runs, replays


def s1_test_c(folder, part="test_C"):
    """Checkpoints with `<part>/` scores -> ({model: [(test_B + part rows, S1 tau)]}, thresholds table)."""
    runs, taus = defaultdict(list), []
    for report in sorted(Path(folder).glob(f"*/{part}/score.json")):
        checkpoint = report.parent.parent
        calibration = json.loads((checkpoint / "calibration.json").read_text(encoding="utf-8"))
        replayed = json.loads(report.read_text(encoding="utf-8"))["calibration"]
        test_b = pd.read_parquet(checkpoint / "scores.parquet")
        parts = (test_b[test_b["part"] == "test_B"], pd.read_parquet(report.parent / "scores.parquet"))
        for method, column in METHODS:
            if method in calibration:
                model = _model_name(checkpoint.name) + ("" if method == "softmax" else "_knn")
                rows = pd.concat([p[["part", "id", "family", "y", column]].rename(columns={column: "score"}) for p in parts],
                                 ignore_index=True)
                runs[model].append((rows, calibration[method]))
                taus.append({"checkpoint": checkpoint.name, "method": method, "tau_S1": calibration[method],
                             f"tau_{part}": replayed.get(method)})
    return runs, pd.DataFrame(taus)


def s2_runs(s2_dir, s3_dir):
    """S2 jobs (Test A scored with an S3 fold `all` model) -> ({model: [(Test A rows, tau)]}, one row per job and
    method with the thresholds and the S3 test TPR / FPR of that model)."""
    runs, rows = defaultdict(list), []
    for job in sorted(p for p in Path(s2_dir).iterdir() if (p / "test_A" / "score.json").exists()):
        tau_s2 = json.loads((job / "test_A" / "score.json").read_text(encoding="utf-8"))["calibration"]
        scores = pd.read_parquet(job / "test_A" / "scores.parquet")
        s3_job = Path(s3_dir) / f"s3_{job.name[3:]}_all"
        own = sorted(job.glob("S3_*.json"))
        for path in own or sorted(s3_job.glob("S3_*.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            method, column = METHODS[1] if "_knn" in run["model"] else METHODS[0]
            model = _model_name(run["model"])
            test = next(r for r in run["results"] if (r["fold"], r["part"], r["family"]) == ("all", "test", "all"))
            runs[model].append((scores[["part", "id", "family", "y", column]].rename(columns={column: "score"}),
                                tau_s2[method]))
            s3_tau = json.loads((s3_job / path.name).read_text(encoding="utf-8"))["tau"]["all"]
            rows.append({"job": job.name, "model": model, "retrained": bool(own), "tau_S2": tau_s2[method],
                         "tau_S3_run": run["tau"]["all"], "tau_S3_collected": s3_tau,
                         "tpr_S3_test": test["tpr"], "fpr_S3_test": test["fpr"]})
    return runs, pd.DataFrame(rows)


def s1_meta(s1_dir="data/processed/s1"):
    """Prompt and off-topic flag per (part, id), also for the typo copies."""
    meta = pd.concat([pd.read_parquet(f"{s1_dir}/{part}.parquet", columns=["id", "prompt", "off_topic"]).assign(part=part)
                      for part in ("test_A", "test_B")])
    return pd.concat([meta, meta.assign(part=meta["part"] + "_typos")], ignore_index=True)


def s1_hits(runs, meta):
    """AI essays with `hit_<i>` per run (seed) and their mean `hit`, sorted by (part, id)."""
    ai = None
    for i, (scores, tau) in enumerate(runs):
        rows = scores[scores["y"] == 1]
        if not np.isfinite(tau) or not np.isfinite(rows["score"]).all():
            raise ValueError("scores and threshold must be finite")
        hits = rows[["part", "id", "family"]].assign(**{f"hit_{i}": (rows["score"] > tau).astype(float)})
        merged = hits if ai is None else ai.merge(hits, on=["part", "id", "family"], validate="1:1")
        if len(merged) != len(hits) or (ai is not None and len(merged) != len(ai)):
            raise ValueError("seeds were scored on different essays")
        ai = merged
    ai["hit"] = ai[[f"hit_{i}" for i in range(len(runs))]].mean(axis=1)
    return ai.merge(meta, on=["part", "id"], how="left").sort_values(["part", "id"], ignore_index=True)


def s1_sets(ai):
    """{name: (AI rows, prompt groups or None)}"""
    a, b = ai[ai["part"] == "test_A"], ai[ai["part"] == "test_B"]
    sets = {"Test A": (a, None), "Test A on-topic": (a[~a["off_topic"].astype(bool)], None),
            "Test A prompt-balanced": (a, a["prompt"]), "Test B": (b, None), "Test B prompt-balanced": (b, b["prompt"])}
    sets.update({f"Test B {family}": (b[b["family"] == family], None) for family in sorted(b["family"].unique())})
    for part in ("test_A_typos", "test_B_typos"):
        rows = ai[ai["part"] == part]
        if len(rows):
            sets[f"{part.replace('test_', 'Test ').replace('_typos', '')} + typos"] = (rows, None)
    return sets


def _tpr(hits, groups):
    hits = np.asarray(hits, dtype=float)
    return hits.mean() if groups is None else np.mean([hits[groups == g].mean() for g in np.unique(groups)])


def s1_report(runs, meta, n_boot=2000):
    """One model's runs -> (TPR table, drop table, per-set CIs)."""
    ai = s1_hits(runs, meta)
    seeds = [f"hit_{i}" for i in range(len(runs))]
    cis, tpr = {}, []
    for name, (rows, groups) in s1_sets(ai).items():
        groups = None if groups is None else groups.to_numpy()
        ci = hits_ci(rows["hit"], groups, n_boot=n_boot, seed=zlib.crc32(name.encode()))
        ci["ids"], ci["per_seed"] = rows["id"].to_numpy(), np.array([_tpr(rows[s], groups) for s in seeds])
        cis[name] = ci
        tpr.append({"set": name, "n_ai": ci["n_ai"], "tpr": ci["tpr"], "lo": ci["lo"], "hi": ci["hi"],
                    "sd": ci["per_seed"].std(ddof=1) if len(seeds) > 1 else np.nan, "seeds": len(seeds)})
    drops = []
    for a, b in DROPS:
        diff = difference_ci(cis[a], cis[b])
        per_seed = cis[a]["per_seed"] - cis[b]["per_seed"]
        drops.append({"comparison": f"{a} → {b}", **diff, "sd": per_seed.std(ddof=1) if len(seeds) > 1 else np.nan,
                      "verdict": verdict(diff, H1A_DROP)})
    return pd.DataFrame(tpr), pd.DataFrame(drops), cis


def drop_difference(x, y, a="Test A", b="Test B", alpha=0.05):
    """How much less model x loses than model y from set a to set b, paired over essays (positive = x loses less)."""
    for s in (a, b):
        if not np.array_equal(x[s]["ids"], y[s]["ids"]):
            raise ValueError(f"{s}: the two models were scored on different essays")
    boots = (y[a]["boots"] - y[b]["boots"]) - (x[a]["boots"] - x[b]["boots"])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"diff": (y[a]["tpr"] - y[b]["tpr"]) - (x[a]["tpr"] - x[b]["tpr"]), "lo": float(lo), "hi": float(hi)}


def h1b_pairs(ai):
    """Clean AI rows -> (job pairs where both essays were kept, filter counts per control model)."""
    control = ai[ai["family_role"] == "control"]
    main = ai.set_index("id")
    missing = sorted(set(control["paired_job_id"]) - set(main.index))
    if missing:
        raise ValueError(f"{len(missing)} paired jobs have no main-model essay, e.g. {missing[0]}")
    paired = main.loc[control["paired_job_id"]]
    if (paired["model_key"].to_numpy() != control["paired_model_key"].to_numpy()).any():
        raise ValueError("paired_model_key does not match the model of the paired essay")
    old_kept, new_kept = ~control["drop_reasons"].astype(bool).to_numpy(), ~paired["drop_reasons"].astype(bool).to_numpy()
    target = control["n_words_target"].to_numpy()
    if (paired["n_words_target"].to_numpy() != target).any():
        raise ValueError("a control essay and its pair have different target lengths")
    bands = pd.cut(target, [lo for lo, _, _ in H1B_BANDS] + [np.inf], right=True, labels=[b for _, _, b in H1B_BANDS])
    pairs = pd.DataFrame({"control_model": control["model_key"].to_numpy(), "main_model": paired["model_key"].to_numpy(),
                          "job": control["paired_job_id"].to_numpy(), "control_id": control["id"].to_numpy(),
                          "main_id": paired.index.to_numpy(), "prompt": control["essay_prompt_name"].to_numpy(),
                          "target": target, "band": bands.astype(str),
                          "words_old": control["n_words"].to_numpy(), "words_new": paired["n_words"].to_numpy()})
    keep = old_kept & new_kept
    filters = (pd.DataFrame({"control_model": pairs["control_model"], "jobs": 1, "old_dropped": ~old_kept,
                             "new_dropped": ~new_kept, "valid_pairs": keep})
               .groupby("control_model").sum().reset_index())
    return pairs[keep].sort_values(["control_model", "job"], ignore_index=True), filters


def h1b_report(runs, pairs, n_boot=2000):
    """Per control model and target-length band: TPR of the old vs the new model on the same jobs, old - new with a
    paired CI, and the verdict."""
    ai = s1_hits(runs, pd.DataFrame(columns=["part", "id"]))
    hits = ai.set_index(["part", "id"])
    seeds = [f"hit_{i}" for i in range(len(runs))]
    rows = []
    for control, group in pairs.groupby("control_model"):
        for band, subset in [("all", group)] + [(b, group[group["band"] == b]) for _, _, b in H1B_BANDS]:
            if subset.empty:
                continue
            old_keys, new_keys = [("test_C", i) for i in subset["control_id"]], [("test_B", i) for i in subset["main_id"]]
            absent = [k for k in old_keys + new_keys if k not in hits.index]
            if absent:
                raise ValueError(f"{len(absent)} paired essays were not scored, e.g. {absent[0]}")
            old, new = hits.loc[old_keys], hits.loc[new_keys]
            seed = zlib.crc32(f"H1b {control} {band}".encode())   # paired over jobs
            a, b = hits_ci(old["hit"], n_boot=n_boot, seed=seed), hits_ci(new["hit"], n_boot=n_boot, seed=seed)
            diff = difference_ci(a, b)
            per_seed = np.array([old[s].mean() - new[s].mean() for s in seeds])
            rows.append({"control_model": control, "main_model": subset["main_model"].iloc[0], "band": band,
                         "jobs": len(subset), "tpr_old": a["tpr"], "lo_old": a["lo"], "hi_old": a["hi"],
                         "tpr_new": b["tpr"], "lo_new": b["lo"], "hi_new": b["hi"], **diff,
                         "sd": per_seed.std(ddof=1) if len(seeds) > 1 else np.nan, "verdict": verdict(diff, 0.0),
                         "target": subset["target"].median(), "words_old": subset["words_old"].median(),
                         "words_new": subset["words_new"].median(), "seeds": len(seeds)})
    return pd.DataFrame(rows)
