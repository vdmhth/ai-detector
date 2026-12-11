"""Split assignments: one long table (scenario, fold, part, table, id, label, family).

S1: train / val / test_A = DAIGT (val and test humans from pool A); test_B = the new main and test-only generators,
test_C = the control models, each with the pool A test humans; the within-family model (llama_3b) is for S3 only.
S3 (LOFO): fold <model_key> holds out one main generator (AI train / val = 90 / 10 by prompt; humans: pool C train,
pool A val / test); fold "all" trains on every main generator and tests the test-only and within-family ones."""

import random
from collections import Counter

from .minhash import match_key

MIN_HUMANS = 1000
UNSEEN_ROLES = ("test_only", "within_family")


def _row(scenario, fold, part, table, row_id, label, family):
    return {"scenario": scenario, "fold": fold, "part": part, "table": table, "id": row_id, "label": label,
            "family": family}


def make_s1(pools, daigt, ai):
    """pools: assign_pools rows; daigt: rows with `part`; ai: cleaned new AI rows (src.preprocessing clean)."""
    out = []
    control = any(row["family_role"] == "control" and not row["drop_reasons"] for row in ai)
    for row in daigt:
        if row["part"]:
            out.append(_row("S1", None, "test_A" if row["part"] == "test" else row["part"], "daigt", row["id"],
                            row["label"], "daigt_" + row["label"]))
    for row in pools:
        if row["pool"] == "A":
            for part in ("val",) if row["part"] == "val" else ("test_A", "test_B") + (("test_C",) if control else ()):
                out.append(_row("S1", None, part, "human", row["id"], "human", "human"))
    for row in ai:
        if not row["drop_reasons"] and row["family_role"] != "within_family":
            part = "test_C" if row["family_role"] == "control" else "test_B"
            out.append(_row("S1", None, part, "ai", row["id"], "ai", row["model_key"]))
    return out


def ai_parts(ai, seed=42, val=0.1):
    """{id: 'train' | 'val'} for kept essays of main generators, stratified by generator and prompt."""
    groups = {}
    for row in ai:
        if not row["drop_reasons"] and row["family_role"] == "main":
            groups.setdefault((row["model_key"], row["essay_prompt_name"]), []).append(row["id"])
    parts = {}
    for (model, prompt), ids in sorted(groups.items()):
        ids.sort()
        random.Random(f"{seed}:s3:{model}:{prompt}").shuffle(ids)
        n_val = round(val * len(ids))
        parts.update({essay_id: "val" if i < n_val else "train" for i, essay_id in enumerate(ids)})
    return parts


def make_s3(pools, ai, seed=42, val=0.1):
    parts = ai_parts(ai, seed, val)
    kept = [row for row in ai if not row["drop_reasons"]]
    main = sorted({row["model_key"] for row in kept if row["family_role"] == "main"})
    out = []
    for fold in main + ["all"]:
        for row in pools:
            if row["pool"] == "C":
                out.append(_row("S3", fold, "train", "human", row["id"], "human", "human"))
            elif row["pool"] == "A":
                out.append(_row("S3", fold, row["part"], "human", row["id"], "human", "human"))
        for row in kept:
            if row["family_role"] == "main" and row["model_key"] != fold:
                part = parts[row["id"]]
            elif row["model_key"] == fold or (fold == "all" and row["family_role"] in UNSEEN_ROLES):
                part = "test"
            else:
                continue
            out.append(_row("S3", fold, part, "ai", row["id"], "ai", row["model_key"]))
    return out


def check(assignments, texts):
    """Leakage checks per scenario and fold (raises ValueError); returns warnings. texts: {(table, id): text}."""
    problems, warnings = [], []
    for key in sorted({(a["scenario"], str(a["fold"])) for a in assignments}):
        rows = [a for a in assignments if (a["scenario"], str(a["fold"])) == key]
        name = key[0] if key[1] == "None" else f"{key[0]}/{key[1]}"
        for part, n in Counter((a["part"], a["table"], a["id"]) for a in rows).items():
            if n > 1:
                problems.append(f"{name}: {part} appears {n} times")
        train = {(a["table"], a["id"]) for a in rows if a["part"] == "train"}
        held = {(a["table"], a["id"]) for a in rows if a["part"] != "train"}
        if train & held:
            problems.append(f"{name}: {len(train & held)} rows in train and in val/test")
        train_keys = {match_key(texts[k]) for k in train}
        leaked = sorted(k for k in held if match_key(texts[k]) in train_keys)
        if leaked:
            problems.append(f"{name}: {len(leaked)} val/test texts also in train, e.g. {leaked[:3]}")
        if key[0] == "S3":
            fitted = {a["family"] for a in rows if a["part"] in ("train", "val")}
            tested = {a["family"] for a in rows if a["part"] == "test" and a["label"] == "ai"}
            if fitted & tested:
                problems.append(f"{name}: generators {sorted(fitted & tested)} in train/val and in test")
        for part in sorted({a["part"] for a in rows if a["part"] != "train"}):
            n = sum(a["part"] == part and a["label"] == "human" for a in rows)
            if n < MIN_HUMANS:
                warnings.append(f"{name}/{part}: only {n} human essays (< {MIN_HUMANS})")
    if problems:
        raise ValueError("Leakage check failed:\n" + "\n".join(problems))
    return warnings
