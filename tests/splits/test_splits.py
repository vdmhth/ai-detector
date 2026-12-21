import random
from collections import Counter

import pytest

from src.splits.assign import ai_parts, check, make_s1, make_s3, make_s4, make_s5, s4_layout
from src.splits.daigt import assign_parts, remove_overlap
from src.splits.minhash import near_duplicates
from src.splits.pools import allocate, assign_pools

WORDS = "students phones school cars energy venus mars driving cities vote college summer online class".split()


def essay(seed, n=200):
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) + str(rng.randrange(50)) for _ in range(n)) + "."


def human(essay_id, prompt, grade, text=None, n_words=200, drop=()):
    return {"id": essay_id, "essay_prompt_name": prompt, "grade": grade, "text": text or essay(essay_id),
            "n_words": n_words, "drop_reasons": list(drop)}


def test_allocate_is_proportional_and_exact():
    assert allocate({"8": 60, "10": 30, "none": 10}, 10) == {"8": 6, "10": 3, "none": 1}
    assert sum(allocate({"a": 7, "b": 5, "c": 1}, 6).values()) == 6
    with pytest.raises(ValueError):
        allocate({"a": 2}, 3)


def test_pools_quotas_strata_and_exclusions():
    rows = [human(f"{p}{i:03d}", p, ["8", "10", None][i % 3] if p == "P1" else "8") for p in ("P1", "P2") for i in range(40)]
    rows += [human("FS1", "P1", "8"), human("C278EDC82048", "P1", "8"), human("SHORT", "P1", "8", n_words=120),
             human("DUP1", "P2", "8", text="same text"), human("DUP2", "P2", "8", text="same text")]
    out = {r["id"]: r for r in assign_pools(rows, {"FS1"}, a_per_prompt=12, val_per_prompt=6, c_per_prompt=18)}
    assert out["FS1"]["pool"] == "D" and out["DUP1"]["pool"] == out["DUP2"]["pool"] == "D"
    assert out["C278EDC82048"]["pool"] is None and out["SHORT"]["pool"] is None
    counts = Counter((r["essay_prompt_name"], r["pool"], r["part"]) for r in out.values())
    for p in ("P1", "P2"):
        assert counts[(p, "A", "val")] == 6 and counts[(p, "A", "test")] == 6 and counts[(p, "C", None)] == 18
    # P1 has three equal grade strata: pool A takes 4 of each
    assert Counter(r["grade"] for r in out.values() if r["essay_prompt_name"] == "P1" and r["pool"] == "A") == {
        "8": 4, "10": 4, None: 4}
    assert assign_pools(rows, {"FS1"}, a_per_prompt=12, val_per_prompt=6, c_per_prompt=18) == list(out.values())


def test_near_duplicates_finds_an_edited_copy_only():
    base = essay(1, 300)
    edited = base.replace(base.split()[10], "changed", 1)
    pairs = near_duplicates({"A1": base}, {"x": edited, "y": essay(2, 300)})
    assert [(c, q) for c, q, _ in pairs] == [("x", "A1")]


def test_daigt_overlap_removal_and_ai_parts():
    pool_a = {"A1": essay(1, 300), "A2": essay(2, 300)}
    rows = [{"id": "d0", "label": "human", "source": "persuade_corpus", "text": pool_a["A1"].upper(), "drop_reasons": []},
            {"id": "d1", "label": "human", "source": "train_essays",
             "text": pool_a["A2"].replace(pool_a["A2"].split()[5], "x", 1), "drop_reasons": []},
            {"id": "d2", "label": "human", "source": "persuade_corpus", "text": essay(3, 300), "drop_reasons": []}]
    rows += [{"id": f"a{i:02d}", "label": "ai", "source": "gpt", "text": essay(100 + i), "drop_reasons": []}
             for i in range(20)]
    rows.append({"id": "short", "label": "ai", "source": "gpt", "text": "too short", "drop_reasons": ["too_short"]})
    log = remove_overlap(rows, pool_a)
    assert {(e["id"], e["kind"]) for e in log} == {("d0", "exact"), ("d1", "near")}
    parts = {r["id"]: r["part"] for r in assign_parts(rows)}
    assert parts["d0"] is parts["d1"] is parts["short"] is None and parts["d2"] == "train"
    assert Counter(p for k, p in parts.items() if k.startswith("a")) == {"train": 16, "val": 2, "test": 2}


def test_s1_assignments_and_leakage_check():
    pools = [{"id": "H1", "pool": "A", "part": "val"}, {"id": "H2", "pool": "A", "part": "test"},
             {"id": "H3", "pool": "C", "part": None}]
    daigt = [{"id": "d1", "label": "ai", "part": "train"}, {"id": "d2", "label": "ai", "part": "test"},
             {"id": "d3", "label": "human", "part": "train"}, {"id": "d4", "label": "ai", "part": None}]
    ai = [{"id": "n1", "model_key": "qwen_9b", "family_role": "main", "drop_reasons": []},
          {"id": "n2", "model_key": "qwen_9b", "family_role": "main", "drop_reasons": ["too_short"]}]
    rows = make_s1(pools, daigt, ai)
    got = Counter((r["part"], r["table"], r["id"]) for r in rows)
    assert set(got) == {("train", "daigt", "d1"), ("train", "daigt", "d3"), ("test_A", "daigt", "d2"),
                        ("val", "human", "H1"), ("test_A", "human", "H2"), ("test_B", "human", "H2"),
                        ("test_B", "ai", "n1")}
    texts = {("daigt", "d1"): "one", ("daigt", "d3"): "two", ("daigt", "d2"): "three", ("human", "H1"): "four",
             ("human", "H2"): "five", ("ai", "n1"): "six"}
    assert all("only" in w for w in check(rows, texts))
    texts[("human", "H2")] = "Two!"          # same words as a training text
    with pytest.raises(ValueError, match="also in train"):
        check(rows, texts)


def test_s1_test_c_holds_control_essays_and_leaves_other_parts_unchanged():
    pools = [{"id": "H1", "pool": "A", "part": "val"}, {"id": "H2", "pool": "A", "part": "test"}]
    daigt = [{"id": "d1", "label": "ai", "part": "train"}, {"id": "d2", "label": "ai", "part": "test"}]
    ai = [{"id": "n1", "model_key": "llama_8b", "family_role": "main", "drop_reasons": []}]
    before = make_s1(pools, daigt, ai)
    control = [{"id": "c1", "model_key": "llama2_7b", "family_role": "control", "drop_reasons": []},
               {"id": "c2", "model_key": "llama2_7b", "family_role": "control", "drop_reasons": ["too_short"]}]
    after = make_s1(pools, daigt, ai + control)
    added = [r for r in after if r not in before]
    assert all(r in after for r in before)
    assert {(r["part"], r["table"], r["id"], r["family"]) for r in added} == {
        ("test_C", "human", "H2", "human"), ("test_C", "ai", "c1", "llama2_7b")}
    # The within-family model (llama_3b) gets its own part test_W; Test B and every other part stay as they were.
    l3b = [{"id": "l1", "model_key": "llama_3b", "family_role": "within_family", "drop_reasons": []},
           {"id": "l2", "model_key": "llama_3b", "family_role": "within_family", "drop_reasons": ["too_short"]}]
    with_w = make_s1(pools, daigt, ai + l3b)
    assert [r for r in with_w if r["part"] != "test_W"] == before
    assert {(r["part"], r["table"], r["id"], r["family"]) for r in with_w if r not in before} == {
        ("test_W", "human", "H2", "human"), ("test_W", "ai", "l1", "llama_3b")}
    assert make_s1(pools, daigt, ai + l3b[1:]) == before
    # Only dropped control essays: no test_C part at all.
    assert make_s1(pools, daigt, ai + control[1:]) == before
    s3 = make_s3(pools, [new_ai(f"q{i}", "qwen") for i in range(10)] + control)
    assert not any(r["id"].startswith("c") for r in s3)


def new_ai(essay_id, model, role="main", prompt="P1", drop=()):
    return {"id": essay_id, "model_key": model, "family_role": role, "essay_prompt_name": prompt,
            "drop_reasons": list(drop)}


def test_s3_lofo_folds_and_all_fold():
    pools = [{"id": "H1", "pool": "A", "part": "val"}, {"id": "H2", "pool": "A", "part": "test"},
             {"id": "H3", "pool": "C", "part": None}, {"id": "H4", "pool": "D", "part": None}]
    ai = [new_ai(f"{m}{i}", m) for m in ("qwen", "llama") for i in range(10)]
    ai += [new_ai("ds1", "deepseek", "test_only"), new_ai("l3b1", "llama_3b", "within_family"),
           new_ai("bad", "qwen", drop=["too_short"])]
    parts = ai_parts(ai)
    assert Counter(parts[f"qwen{i}"] for i in range(10)) == {"train": 9, "val": 1} and "ds1" not in parts
    rows = make_s3(pools, ai)
    folds = {}
    for r in rows:
        folds.setdefault(r["fold"], Counter())[(r["part"], r["family"])] += 1
    assert set(folds) == {"qwen", "llama", "all"}
    assert folds["qwen"] == {("train", "human"): 1, ("val", "human"): 1, ("test", "human"): 1,
                             ("train", "llama"): 9, ("val", "llama"): 1, ("test", "qwen"): 10}
    assert folds["all"][("test", "deepseek")] == folds["all"][("test", "llama_3b")] == 1
    assert folds["all"][("train", "qwen")] == 9 and ("test", "qwen") not in folds["all"]
    assert not any(r["id"] in ("H4", "bad") for r in rows)
    texts = {("human", h): h for h in ("H1", "H2", "H3")} | {("ai", r["id"]): r["id"] for r in ai}
    check(rows, texts)
    leak = rows + [{"scenario": "S3", "fold": "qwen", "part": "train", "table": "ai", "id": "qwen0x",
                    "label": "ai", "family": "qwen"}]
    with pytest.raises(ValueError, match="in train/val and in test"):
        check(leak, {**texts, ("ai", "qwen0x"): "unique"})


def test_s4_prompt_folds_and_the_in_prompt_control():
    tasks = {f"i{k}": "independent" for k in range(8)} | {f"s{k}": "source-based" for k in range(7)}
    pools = [{"id": f"H{p}{k}", "pool": pool, "part": "test" if pool == "A" else None, "essay_prompt_name": p}
             for p in tasks for k, pool in enumerate("AACCCC")]
    ai = [{**new_ai(f"{m}-{p}-{k}", m, prompt=p), "task": t} for p, t in tasks.items() for m in ("qwen", "llama")
          for k in range(6)]
    ai.append({**new_ai("ds", "deepseek", "test_only", prompt="i0"), "task": "independent"})
    layout = s4_layout(tasks)
    assert sorted(p for test, _ in layout for p in test) == sorted(tasks)                 # every prompt tested once
    for test, val in layout:
        assert {tasks[p] for p in test} == {"independent", "source-based"} and not set(test) & set(val)
        assert sorted(tasks[p] for p in val) == ["independent", "source-based"]
    prompt = {r["id"]: r["essay_prompt_name"] for r in pools + ai}
    rows = make_s4(pools, ai)
    assert {r["scenario"] for r in rows} == {"S4"} and "ds" not in {r["id"] for r in rows}
    for i, (test, val) in enumerate(layout):
        fold = [r for r in rows if r["fold"] == f"p{i}"]
        parts = {r["part"] for r in fold if prompt[r["id"]] in test} | {r["part"] for r in fold if prompt[r["id"]] in val}
        assert parts == {"test", "val"}
        train = {prompt[r["id"]] for r in fold if r["part"] == "train"}
        assert not train & (set(test) | set(val)) and len(train) == 10
        assert all(r["part"] != "train" for r in fold if r["table"] == "human" and r["id"][-1] in "01")   # pool A: no train
    control = make_s4(pools, ai, control=True)
    sizes = lambda rs: Counter((r["fold"], r["part"], r["label"]) for r in rs)
    assert {r["scenario"] for r in control} == {"S4C"} and sizes(control).keys() == sizes(rows).keys()
    test0 = {prompt[r["id"]] for r in control if r["fold"] == "p0" and r["part"] == "test"}
    train0 = {prompt[r["id"]] for r in control if r["fold"] == "p0" and r["part"] == "train"}
    assert len(test0) > 3 and test0 <= train0                                            # real prompts seen in training
    assert make_s4(pools, ai, control=True) == control


def test_s5_holds_out_one_family_on_the_s4_test_prompts():
    tasks = {f"i{k}": "independent" for k in range(8)} | {f"s{k}": "source-based" for k in range(7)}
    pools = [{"id": f"H{p}{k}", "pool": pool, "part": "test" if pool == "A" else None, "essay_prompt_name": p}
             for p in tasks for k, pool in enumerate("AACCCC")]
    ai = [{**new_ai(f"{m}-{p}-{k}", m, prompt=p), "task": t} for p, t in tasks.items() for m in ("qwen", "llama", "gemma")
          for k in range(6)]
    s4 = [r for r in make_s4(pools, ai) if r["fold"] == "p1"]
    rows = make_s5(pools, ai, combos=[("llama", "p1")])
    assert {(r["scenario"], r["fold"]) for r in rows} == {("S5", "llama_p1")}
    key = lambda r: (r["part"], r["table"], r["id"])
    assert {key(r) for r in rows if r["label"] == "human"} == {key(r) for r in s4 if r["label"] == "human"}
    test_ai = {key(r) for r in rows if r["label"] == "ai" and r["part"] == "test"}
    assert test_ai == {key(r) for r in s4 if r["family"] == "llama" and r["part"] == "test"} and test_ai
    assert not any(r["family"] == "llama" for r in rows if r["part"] != "test")                # held out of train / val
    assert {key(r) for r in rows if r["label"] == "ai" and r["part"] != "test"} ==         {key(r) for r in s4 if r["label"] == "ai" and r["part"] != "test" and r["family"] != "llama"}
    texts = {("human", r["id"]): r["id"] for r in pools} | {("ai", r["id"]): r["id"] for r in ai}
    check(rows, texts)
