"""Split assignments: one long table (scenario, fold, part, table, id, label, family).

S1: train / val / test_A = DAIGT (val and test humans from pool A); test_B = the new main and test-only generators,
test_C = the control models, test_W = the within-family model (llama_3b), each with the pool A test humans.
S3 (LOFO): fold <model_key> holds out one main generator (AI train / val = 90 / 10 by prompt; humans: pool C train,
pool A val / test); fold "all" trains on every main generator and tests the test-only and within-family ones.
S4: 5 folds of 3 test prompts mixing both task types, val = one prompt per task type. S4C: the same folds on random
pseudo-prompts, so every test essay's real prompt is also in train.
S5: an S4 fold with one family out of train / val and as the only test AI; fold `<family>_<fold>`."""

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
    extra = tuple(part for part, role in (("test_C", "control"), ("test_W", "within_family"))
                  if any(row["family_role"] == role and not row["drop_reasons"] for row in ai))
    for row in daigt:
        if row["part"]:
            out.append(_row("S1", None, "test_A" if row["part"] == "test" else row["part"], "daigt", row["id"],
                            row["label"], "daigt_" + row["label"]))
    for row in pools:
        if row["pool"] == "A":
            for part in ("val",) if row["part"] == "val" else ("test_A", "test_B") + extra:
                out.append(_row("S1", None, part, "human", row["id"], "human", "human"))
    for row in ai:
        if not row["drop_reasons"]:
            part = {"control": "test_C", "within_family": "test_W"}.get(row["family_role"], "test_B")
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


S4_FOLDS = 5


def s4_layout(prompt_task, seed=42):
    """{prompt: task} -> [(test prompts, val prompts)] per fold; prompts are dealt by task type so folds mix both."""
    rng = random.Random(f"{seed}:s4")
    by_task = {}
    for prompt, task in sorted(prompt_task.items()):
        by_task.setdefault(task, []).append(prompt)
    tasks = sorted(by_task, key=lambda t: (-len(by_task[t]), t))
    for task in tasks:
        rng.shuffle(by_task[task])
    order = [p for task in tasks for p in by_task[task]]
    layout = []
    for i in range(S4_FOLDS):
        test = sorted(order[i::S4_FOLDS])
        val = sorted(rng.choice(sorted(p for p in by_task[task] if p not in test)) for task in tasks)
        layout.append((test, val))
    return layout


def make_s4(pools, ai, seed=42, control=False):
    """S4 (or S4C with `control`) assignments; pools / ai rows need `essay_prompt_name`, ai rows also `task`."""
    kept = [row for row in ai if not row["drop_reasons"] and row["family_role"] == "main"]
    humans = [row for row in pools if row["pool"] in ("A", "C")]
    prompt_task = {row["essay_prompt_name"]: row["task"] for row in kept}
    prompt = {("ai", r["id"]): r["essay_prompt_name"] for r in kept}
    prompt.update({("human", r["id"]): r["essay_prompt_name"] for r in humans})
    if control:
        names, strata = sorted(prompt_task), {}
        for r in kept:
            strata.setdefault(("ai", r["model_key"], r["essay_prompt_name"]), []).append(("ai", r["id"]))
        for r in humans:
            strata.setdefault(("human", r["pool"], r["essay_prompt_name"]), []).append(("human", r["id"]))
        for key, members in sorted(strata.items()):
            members.sort()
            rng = random.Random(f"{seed}:s4c:{'/'.join(key)}")
            rng.shuffle(members)
            offset = rng.randrange(len(names))
            prompt.update({m: names[(offset + i) % len(names)] for i, m in enumerate(members)})
    scenario, out = "S4C" if control else "S4", []
    for i, (test, val) in enumerate(s4_layout(prompt_task, seed)):
        part_of = {**{p: "test" for p in test}, **{p: "val" for p in val}}
        for r in humans:
            part = part_of.get(prompt[("human", r["id"])], "train")
            if part != "train" or r["pool"] == "C":            # training humans: pool C only
                out.append(_row(scenario, f"p{i}", part, "human", r["id"], "human", "human"))
        for r in kept:
            out.append(_row(scenario, f"p{i}", part_of.get(prompt[("ai", r["id"])], "train"), "ai", r["id"], "ai",
                            r["model_key"]))
    return out


S5_COMBOS = (("llama_8b", "p4"), ("llama_8b", "p2"), ("qwen_9b", "p4"))   # fixed before any S5 run


def make_s5(pools, ai, seed=42, combos=S5_COMBOS):
    s4 = make_s4(pools, ai, seed)
    out = []
    for family, fold in combos:
        for r in s4:
            if r["fold"] != fold or (r["label"] == "ai" and (r["family"] == family) != (r["part"] == "test")):
                continue
            out.append({**r, "scenario": "S5", "fold": f"{family}_{fold}"})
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
        if key[0] in ("S3", "S5"):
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
