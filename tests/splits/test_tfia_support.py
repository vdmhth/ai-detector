import pandas as pd

from src.splits.tfia import make_tfia, make_tfia_s3


def _part(prefix, sources, per_prompt, prompts=15, off_topic=False):
    rows = [{"id": f"{prefix}-{s}-{p}-{k}", "y": 1, "source": s, "prompt": f"p{p:02d}", "off_topic": off_topic}
            for s in sources for p in range(prompts) for k in range(per_prompt)]
    rows += [{"id": f"{prefix}-h{k}", "y": 0, "source": "human", "prompt": "p00", "off_topic": False} for k in range(20)]
    return pd.DataFrame(rows)


def test_support_sets_are_nested_prompt_balanced_capped_and_deterministic():
    test_b = _part("b", ["qwen_9b", "deepseek_flash"], per_prompt=10)
    test_a = pd.concat([_part("a", ["daigt"], per_prompt=8), _part("off", ["daigt"], per_prompt=2, off_topic=True)])
    support = make_tfia(test_a, test_b, draws=3)
    sizes = support.groupby(["set", "family", "draw"]).size()
    assert sizes[("support", "qwen_9b", 0)] == 100 and sizes[("support", "deepseek_flash", 0)] == 50
    assert sizes[("support_seen", "daigt_ai", 2)] == 100
    for _, g in support.groupby(["set", "family", "draw"]):
        assert g["rank"].tolist() == list(range(len(g))) and g["id"].is_unique
        assert g.sort_values("rank")["prompt"].head(15).nunique() == 15       # every 15-prefix covers all prompts
    seen = support[support["set"] == "support_seen"]
    assert not seen["id"].str.startswith("off").any()                            # off-topic DAIGT AI never used
    qwen = support[support["family"] == "qwen_9b"]
    assert qwen["id"].str.startswith("b-qwen_9b").all() and not support["id"].str.contains("-h").any()
    first = qwen.groupby("draw")["id"].apply(list)
    assert first[0] != first[1]                                                  # draws differ
    assert make_tfia(test_a, test_b, draws=3).equals(support)                    # deterministic


def test_s3_support_comes_from_the_held_out_test_and_seen_from_val():
    rows = pd.DataFrame([{"fold": f, "part": part, "id": f"{f}-{part}-{p}-{k}", "prompt": f"p{p:02d}"}
                         for f in ("qwen_9b", "llama_8b", "all") for part in ("test", "val", "train")
                         for p in range(15) for k in range(8)])
    support = make_tfia_s3(rows, draws=2)
    assert set(support["fold"]) == {"llama_8b", "qwen_9b"}                      # fold `all` has no held-out family
    sizes = support.groupby(["fold", "set", "family", "draw"]).size()
    assert sizes[("qwen_9b", "support", "qwen_9b", 1)] == 100 and sizes[("qwen_9b", "support_seen", "seen", 0)] == 100
    for (fold, set_name), g in support.groupby(["fold", "set"]):
        assert g["id"].str.startswith(f"{fold}-{'test' if set_name == 'support' else 'val'}-").all()
    assert make_tfia_s3(rows, draws=2).equals(support)
