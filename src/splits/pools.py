"""Disjoint human pools from the cleaned PERSUADE essays, stratified by grade within each prompt.
A: 200 per prompt, val / test 100 / 100. C: 400 per prompt, training. D: the rest, incl. the fact-sheet essays."""

import random
from collections import Counter

MIN_POOL_WORDS = 150
REPEATED_TEXT_IDS = {"C278EDC82048"}   # Cowboy essay of 1,656 words repeating one paragraph


def allocate(sizes, total):
    """Split `total` over strata in proportion to `sizes` (largest remainder)."""
    n = sum(sizes.values())
    if total > n:
        raise ValueError(f"cannot draw {total} from {n}")
    exact = {key: total * size / n for key, size in sizes.items()}
    quota = {key: int(value) for key, value in exact.items()}
    for key in sorted(exact, key=lambda k: (-(exact[k] - quota[k]), str(k)))[:total - sum(quota.values())]:
        quota[key] += 1
    return quota


def _stratum(row):
    return "none" if row["grade"] in (None, "") else str(row["grade"])


def assign_pools(rows, fact_sheet_ids, seed=42, a_per_prompt=200, val_per_prompt=100, c_per_prompt=400):
    texts = Counter(row["text"] for row in rows)
    out, candidates = {}, {}
    for row in rows:
        reason = None
        if row["id"] in REPEATED_TEXT_IDS:
            pool, reason = None, "repeated_text"
        elif row["drop_reasons"] or row["n_words"] < MIN_POOL_WORDS:
            pool, reason = None, "ineligible"
        elif row["id"] in fact_sheet_ids:
            pool, reason = "D", "fact_sheet"
        elif texts[row["text"]] > 1:
            pool, reason = "D", "duplicate_text"
        else:
            candidates.setdefault(row["essay_prompt_name"], {}).setdefault(_stratum(row), []).append(row["id"])
            pool = "pending"
        out[row["id"]] = {"id": row["id"], "essay_prompt_name": row["essay_prompt_name"], "grade": row["grade"],
                          "pool": pool, "part": None, "reason": reason}
    for prompt, strata in sorted(candidates.items()):
        for grade, ids in strata.items():
            ids.sort()
            random.Random(f"{seed}:{prompt}:{grade}").shuffle(ids)
        if sum(map(len, strata.values())) < a_per_prompt + c_per_prompt:
            raise ValueError(f"{prompt}: fewer than {a_per_prompt + c_per_prompt} eligible essays")
        a_quota = allocate({g: len(ids) for g, ids in strata.items()}, a_per_prompt)
        val_quota = allocate({g: q for g, q in a_quota.items() if q}, val_per_prompt)
        rest = {g: ids[a_quota[g]:] for g, ids in strata.items()}
        c_quota = allocate({g: len(ids) for g, ids in rest.items()}, c_per_prompt)
        for grade, ids in strata.items():
            for i, essay_id in enumerate(ids):
                if i < a_quota[grade]:
                    out[essay_id].update(pool="A", part="val" if i < val_quota.get(grade, 0) else "test")
                elif i < a_quota[grade] + c_quota[grade]:
                    out[essay_id]["pool"] = "C"
                else:
                    out[essay_id]["pool"] = "D"
    return [out[row["id"]] for row in rows]
