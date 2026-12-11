"""S1 report tables: TPR with bootstrap CIs on Test A (also on-topic and prompt-balanced), Test B and the typo copies,
and the Test A -> Test B drop.

An essay's hit is the share of seeds that flag it (each seed with its own val threshold). Each set is resampled
with a seed derived from its name, so two models scored on the same essays are paired."""

import zlib

import numpy as np
import pandas as pd

from .metrics import difference_ci, hits_ci, verdict

H1A_DROP = 0.20  # fixed before the runs
DROPS = (("Test A", "Test B"), ("Test A on-topic", "Test B"), ("Test A prompt-balanced", "Test B prompt-balanced"))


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
