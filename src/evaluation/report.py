"""S1 report tables: TPR with bootstrap CIs on Test A (also on-topic and prompt-balanced), Test B and the typo copies,
and the Test A -> Test B drop."""

import pandas as pd

from .metrics import difference_ci, tpr_ci, verdict

H1A_DROP = 0.20  # fixed before the runs
DROPS = (("Test A", "Test B"), ("Test A on-topic", "Test B"), ("Test A prompt-balanced", "Test B prompt-balanced"))


def s1_meta(s1_dir="data/processed/s1"):
    """Prompt and off-topic flag per (part, id), also for the typo copies."""
    meta = pd.concat([pd.read_parquet(f"{s1_dir}/{part}.parquet", columns=["id", "prompt", "off_topic"]).assign(part=part)
                      for part in ("test_A", "test_B")])
    return pd.concat([meta, meta.assign(part=meta["part"] + "_typos")], ignore_index=True)


def s1_sets(scores, meta):
    """{name: (AI rows, prompt groups or None)}"""
    ai = scores[scores["y"] == 1].merge(meta, on=["part", "id"], how="left")
    a, b = ai[ai["part"] == "test_A"], ai[ai["part"] == "test_B"]
    sets = {"Test A": (a, None), "Test A on-topic": (a[~a["off_topic"].astype(bool)], None),
            "Test A prompt-balanced": (a, a["prompt"]), "Test B": (b, None), "Test B prompt-balanced": (b, b["prompt"])}
    sets.update({f"Test B {family}": (b[b["family"] == family], None) for family in sorted(b["family"].unique())})
    for part in ("test_A_typos", "test_B_typos"):
        rows = ai[ai["part"] == part]
        if len(rows):
            sets[f"{part.replace('test_', 'Test ').replace('_typos', '')} + typos"] = (rows, None)
    return sets


def s1_report(scores, tau, meta, n_boot=2000):
    """-> (TPR table with 95% CIs, drop table with the H1a verdict) for one model's S1 scores."""
    cis = {name: tpr_ci(rows["score"], tau, groups, n_boot=n_boot, seed=k)
           for k, (name, (rows, groups)) in enumerate(s1_sets(scores, meta).items())}
    tpr = pd.DataFrame([{"set": name, **{k: v for k, v in ci.items() if k != "boots"}} for name, ci in cis.items()])
    drops = []
    for a, b in DROPS:
        diff = difference_ci(cis[a], cis[b])
        drops.append({"comparison": f"{a} → {b}", **diff, "verdict": verdict(diff, H1A_DROP)})
    return tpr, pd.DataFrame(drops)
