"""Report tables for the fold scenarios (S3, S4, S4C, S5): TPR with bootstrap CIs per fold, the mean over folds,
fold `all` per unseen generator, and paired comparisons between models and scenarios.

An essay's hit is the share of seeds that flag it; only seeds that cover every fold of a model are used. Each set is
resampled with a seed derived from its name, so two models are paired."""

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import evaluate, hits_ci, verdict

H2A_GAIN = 0.03  # fixed before the runs
KEY = ["fold", "part", "table", "id", "family"]


def read_s3(paths):
    """Result JSONs -> one row per (model, seed, fold, part, essay) with its score and the fold's threshold."""
    frames = []
    for path in map(Path, paths):
        run = json.loads(path.read_text(encoding="utf-8"))
        match = re.search(r"_s(\d+)$", run["model"])
        model, seed = (run["model"][:match.start()], int(match.group(1))) if match else (run["model"], 0)
        scores = pd.read_parquet(path.parent / "scores" / f"{path.stem}.parquet")
        if set(scores["fold"]) != set(run["tau"]):
            raise ValueError(f"{path.name}: scores and thresholds cover different folds")
        frames.append(scores[KEY + ["y", "score"]].assign(model=model, seed=seed, tau=scores["fold"].map(run["tau"]),
                                                          scenario=run.get("scenario", "S3")))
    scores = pd.concat(frames, ignore_index=True)
    if scores.duplicated(["scenario", "model", "seed"] + KEY).any():
        raise ValueError("an essay is scored twice for the same scenario, model, seed and fold")
    return scores


def coverage(scores):
    """Folds per model and seed; `used` if the seed covers every fold of its model."""
    folds = scores.groupby(["model", "seed"])["fold"].nunique().rename("folds").reset_index()
    folds["used"] = folds["folds"] == folds.groupby("model")["folds"].transform("max")
    return folds


def _seed_metrics(rows):
    """FPR and AUROC, mean over seeds."""
    out = [evaluate(r["y"], r["score"], r["tau"].iloc[0]) for _, r in rows.groupby("seed")]
    return {k: float(np.mean([o[k] for o in out])) for k in ("fpr", "auroc")}


def s3_report(scores, n_boot=2000):
    """-> (one row per model and set: TPR, CI, sd over seeds, FPR, AUROC; per-set CIs)"""
    used = coverage(scores)
    scores = scores.merge(used[used["used"]][["model", "seed"]], on=["model", "seed"])
    rows, cis = [], {}
    for model, runs in scores.groupby("model"):
        seeds = sorted(runs["seed"].unique())
        ai = runs[runs["y"] == 1].assign(hit=lambda r: (r["score"] > r["tau"]).astype(float))
        wide = ai.pivot(index=KEY, columns="seed", values="hit").sort_index()
        if wide.isna().any().any():
            raise ValueError(f"{model}: seeds were scored on different essays")
        wide = wide.reset_index().assign(hit=wide.mean(axis=1).to_numpy())
        lofo = sorted(f for f in wide["fold"].unique() if f != "all")
        sets = {fold: (wide[(wide["fold"] == fold) & (wide["part"] == "test")], [(fold, "test", None)]) for fold in lofo}
        for name, part in (("LOFO mean", "test"), ("LOFO mean + typos", "test_typos")):
            subset = wide[(wide["fold"] != "all") & (wide["part"] == part)]
            if len(subset):
                sets[name] = (subset, [(fold, part, None) for fold in lofo])
        unseen = wide[(wide["fold"] == "all") & (wide["part"] == "test")]
        for family in sorted(unseen["family"].unique()):
            sets[f"all → {family}"] = (unseen[unseen["family"] == family], [("all", "test", family)])
        for name, (subset, slices) in sets.items():
            groups = subset["fold"].to_numpy() if name.startswith("LOFO") else None
            ci = hits_ci(subset["hit"], groups, n_boot=n_boot, seed=zlib.crc32(f"S3 {name}".encode()))
            per_fold = lambda column: subset.groupby("fold")[column].mean().mean()
            ci["ids"] = (subset["fold"] + "/" + subset["table"] + "/" + subset["id"]).to_numpy()
            ci["per_seed"] = np.array([per_fold(s) for s in seeds])
            cis[(model, name)] = ci
            extra = []
            for fold, part, family in slices:
                r = runs[(runs["fold"] == fold) & (runs["part"] == part)]
                extra.append(_seed_metrics(r if family is None else r[(r["y"] == 0) | (r["family"] == family)]))
            rows.append({"model": model, "set": name, "n_ai": ci["n_ai"], "tpr": ci["tpr"], "lo": ci["lo"],
                         "hi": ci["hi"], "sd": ci["per_seed"].std(ddof=1) if len(seeds) > 1 else np.nan,
                         "fpr": np.mean([e["fpr"] for e in extra]), "auroc": np.mean([e["auroc"] for e in extra]),
                         "seeds": len(seeds)})
    return pd.DataFrame(rows), cis


def _hits(scores, scenario, seeds):
    """Test essays of one scenario -> (y, share of `seeds` that flag it) by (table, id)."""
    rows = scores[(scores["scenario"] == scenario) & (scores["part"] == "test") & scores["seed"].isin(seeds)]
    rows = rows.assign(hit=(rows["score"] > rows["tau"]).astype(float))
    if rows.duplicated(["seed", "table", "id"]).any():
        raise ValueError(f"{scenario}: an essay is in the test part of two folds")
    return rows.groupby(["table", "id"]).agg(y=("y", "first"), hit=("hit", "mean"))


def h2c_drops(scores, reference="m0_tfidf_logreg", n_boot=2000, alpha=0.05):
    """S4C (prompts seen in training) vs S4 (new prompts), paired over essays -> (per model: TPR drop and FPR rise
    with CIs; per model: drop of `reference` minus its drop)."""
    rows, draws = [], {}
    for model, runs in scores.groupby("model"):
        seeds = sorted(set(runs.loc[runs["scenario"] == "S4", "seed"]) & set(runs.loc[runs["scenario"] == "S4C", "seed"]))
        if not seeds:
            continue
        new, seen = _hits(runs, "S4", seeds), _hits(runs, "S4C", seeds)
        if not new.index.sort_values().equals(seen.index.sort_values()):
            raise ValueError(f"{model}: S4 and S4C test different essays")
        both = seen.join(new, lsuffix="_seen", rsuffix="_new").sort_index()
        auroc = {s: np.mean([evaluate(r["y"], r["score"], r["tau"].iloc[0])["auroc"]
                             for _, r in runs[(runs["scenario"] == s) & (runs["part"] == "test")
                                              & runs["seed"].isin(seeds)].groupby(["seed", "fold"])])
                 for s in ("S4C", "S4")}
        row = {"model": model, "seeds": len(seeds)}
        for label, y, sign, name in (("tpr", 1, 1, "drop"), ("fpr", 0, -1, "rise")):
            part = both[both["y_seen"] == y]
            change = sign * (part["hit_seen"] - part["hit_new"]).to_numpy()
            idx = np.random.default_rng(zlib.crc32(f"H2c {label}".encode())).integers(0, len(change), (n_boot, len(change)))
            boots = change[idx].mean(axis=1)
            if label == "tpr":
                draws[model] = (part.index, change, idx)
            lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
            row |= {f"{label}_seen": part["hit_seen"].mean(), f"{label}_new": part["hit_new"].mean(),
                    f"{label}_{name}": change.mean(), f"{label}_{name}_lo": lo, f"{label}_{name}_hi": hi}
        rows.append(row | {"auroc_seen": auroc["S4C"], "auroc_new": auroc["S4"]})
    versus = []
    if reference in draws:
        ref_index, ref_change, idx = draws[reference]
        for model, (index, change, _) in draws.items():
            if model == reference:
                continue
            if not index.equals(ref_index):
                raise ValueError(f"{model}: other AI essays than {reference}")
            diff = ref_change - change
            lo, hi = np.quantile(diff[idx].mean(axis=1), [alpha / 2, 1 - alpha / 2])
            versus.append({"reference": reference, "model": model, "diff": diff.mean(), "lo": lo, "hi": hi,
                           "ref_drops_more": lo > 0})
    return pd.DataFrame(rows), pd.DataFrame(versus)


def paired_gain(cis, x, y, name="LOFO mean", threshold=H2A_GAIN, alpha=0.05):
    """TPR(x) - TPR(y) on set `name`, paired over essays, with its verdict."""
    a, b = cis[(x, name)], cis[(y, name)]
    if not np.array_equal(a["ids"], b["ids"]):
        raise ValueError(f"{name}: {x} and {y} were scored on different essays")
    lo, hi = np.quantile(a["boots"] - b["boots"], [alpha / 2, 1 - alpha / 2])
    diff = {"diff": a["tpr"] - b["tpr"], "lo": float(lo), "hi": float(hi)}
    sd = (a["per_seed"] - b["per_seed"]).std(ddof=1) if len(a["per_seed"]) == len(b["per_seed"]) > 1 else np.nan
    return {"x": x, "y": y, "set": name, **diff, "sd": sd, "verdict": verdict(diff, threshold)}
