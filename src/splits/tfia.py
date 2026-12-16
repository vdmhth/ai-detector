"""TFIA support sets (kept outside assignments.parquet).

python -m src.splits.tfia [--s1 data/processed/s1] [--out data/processed/s1_tfia.parquet]
python -m src.splits.tfia --scenario S3 [--out data/processed/s3_tfia.parquet]

S1: `support` = 100 Test B essays per new family (DeepSeek 50), `support_seen` = on-topic DAIGT AI of Test A.
S3: per LOFO fold, `support` from the held-out family, `support_seen` from the fold's val.
Each draw (0..4) is a random order cycling through the prompts, so any prefix is prompt-balanced."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SIZE, CAPS, DRAWS = 100, {"deepseek_flash": 50}, 5


def prompt_cycle(rows, rng):
    """Row order that takes one essay per prompt in turn (prompts and essays shuffled by `rng`)."""
    groups = {p: list(rng.permutation(g["id"].to_numpy())) for p, g in rows.groupby("prompt", sort=True)}
    prompts = list(rng.permutation(sorted(groups)))
    order = []
    for turn in range(max(map(len, groups.values()))):
        order += [(groups[p][turn], p) for p in prompts if turn < len(groups[p])]
    return order


def _draws(pools, size, caps, draws, seed):
    """pools: [(set, family, rows with id and prompt, rng key, extra columns)] -> support rows."""
    rows = []
    for draw in range(draws):
        for set_name, family, pool, key, extra in pools:
            rng = np.random.default_rng([seed, draw, sum(map(ord, key))])
            for rank, (essay, prompt) in enumerate(prompt_cycle(pool, rng)[:caps.get(family, size)]):
                rows.append({**extra, "set": set_name, "family": family, "draw": draw, "rank": rank, "id": essay,
                             "prompt": prompt})
    return pd.DataFrame(rows)


def make_tfia(test_a, test_b, size=SIZE, caps=CAPS, draws=DRAWS, seed=0):
    """S1 support table from test_A / test_B (id, y, source, prompt, off_topic)."""
    pools = [("support", family, g) for family, g in test_b[test_b["y"] == 1].groupby("source", sort=True)]
    seen = test_a[(test_a["y"] == 1) & ~test_a["off_topic"].astype(bool)]
    pools.append(("support_seen", "daigt_ai", seen))
    return _draws([(s, f, g, f"{s}/{f}", {}) for s, f, g in pools], size, caps, draws, seed)


def make_tfia_s3(rows, size=SIZE, draws=DRAWS, seed=0):
    """S3 support table (with a `fold` column) from the AI rows (fold, part, id, prompt)."""
    pools = []
    for fold, g in rows[rows["fold"] != "all"].groupby("fold", sort=True):
        pools += [("support", fold, g[g["part"] == "test"], f"s3/{fold}/support", {"fold": fold}),
                  ("support_seen", "seen", g[g["part"] == "val"], f"s3/{fold}/support_seen", {"fold": fold})]
    return _draws(pools, size, {}, draws, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=["S1", "S3"], default="S1")
    parser.add_argument("--s1", default="data/processed/s1")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.scenario == "S1":
        out = args.out or "data/processed/s1_tfia.parquet"
        parts = {p: pd.read_parquet(Path(args.s1) / f"{p}.parquet") for p in ("test_A", "test_B")}
        support = make_tfia(parts["test_A"], parts["test_B"])
    else:
        from .load import read_assignments
        out = args.out or "data/processed/s3_tfia.parquet"
        a = read_assignments()
        ai = a[(a["scenario"] == "S3") & (a["label"] == "ai")]
        prompts = pd.read_json("data/interim/clean/ai.jsonl", lines=True).set_index("id")["essay_prompt_name"]
        support = make_tfia_s3(ai.assign(prompt=ai["id"].map(prompts)))
    support.to_parquet(out, index=False)
    keys = ["fold", "set", "family"] if "fold" in support else ["set", "family"]
    print(support.groupby(keys)["id"].nunique().to_string(), f"\n-> {out}")


if __name__ == "__main__":
    main()
