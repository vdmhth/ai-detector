import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import difference_ci, tpr_ci, verdict
from src.evaluation.report import drop_difference, s1_report


def test_tpr_ci_and_prompt_balanced_mean():
    scores = np.r_[np.ones(90), np.zeros(10)]
    ci = tpr_ci(scores, 0.5, n_boot=500)
    assert ci["tpr"] == pytest.approx(0.9) and ci["lo"] < 0.9 < ci["hi"] and ci["n_ai"] == 100
    groups = np.r_[["a"] * 90, ["b"] * 10]  # prompt a all detected, prompt b none
    assert tpr_ci(scores, 0.5, groups, n_boot=200)["tpr"] == pytest.approx(0.5)
    assert tpr_ci(np.ones(50), 0.5, n_boot=100)["lo"] == 1.0


def test_difference_ci_and_verdicts():
    high, low = tpr_ci(np.r_[np.ones(95), np.zeros(5)], 0.5, seed=1), tpr_ci(np.r_[np.ones(60), np.zeros(40)], 0.5, seed=2)
    diff = difference_ci(high, low)
    assert diff["diff"] == pytest.approx(0.35) and 0 < diff["lo"] < 0.35 < diff["hi"]
    assert verdict(diff, 0.20) == "supported" and verdict(diff, 0.50) == "partially supported"
    assert verdict({"diff": 0.01, "lo": -0.02, "hi": 0.04}, 0.2) == "not supported"
    assert verdict({"diff": -0.1, "lo": -0.15, "hi": -0.05}, 0.2) == "contradicted"


def test_s1_report_slices_and_drop():
    rows, meta = [], []
    for part, prompt, off, n, hit in (("test_A", "p1", False, 50, 1.0), ("test_A", "p2", True, 50, 1.0),
                                      ("test_B", "p1", False, 50, 1.0), ("test_B", "p2", False, 50, 0.0)):
        for k in range(n):
            i = f"{part}-{prompt}-{k}"
            rows.append({"part": part, "id": i, "y": 1, "family": "qwen_9b" if part == "test_B" else "daigt",
                         "score": hit})
            meta.append({"part": part, "id": i, "prompt": prompt, "off_topic": off})
    tpr, drops, _ = s1_report([(pd.DataFrame(rows), 0.5)], pd.DataFrame(meta), n_boot=300)
    got = tpr.set_index("set")["tpr"]
    assert got["Test A"] == 1.0 and got["Test A on-topic"] == 1.0 and got["Test B"] == 0.5
    assert got["Test B prompt-balanced"] == 0.5 and got["Test B qwen_9b"] == 0.5
    assert drops.set_index("comparison").loc["Test A → Test B", "verdict"] == "supported"


def _scores(test_b_hits):
    rows = [{"part": "test_A", "id": f"a{k}", "y": 1, "family": "daigt", "score": 1.0} for k in range(40)]
    rows += [{"part": "test_B", "id": f"b{k}", "y": 1, "family": "qwen_9b", "score": float(h)}
             for k, h in enumerate(test_b_hits)]
    rows += [{"part": "test_A", "id": "h0", "y": 0, "family": "human", "score": 0.0}]
    meta = [{"part": r["part"], "id": r["id"], "prompt": "p1", "off_topic": False} for r in rows]
    return pd.DataFrame(rows), pd.DataFrame(meta)


def test_s1_report_averages_seeds_and_pairs_drop_differences():
    s0, meta = _scores([1] * 30 + [0] * 10)        # seed 0: Test B TPR 0.75
    s1, _ = _scores([1] * 10 + [0] * 30)           # seed 1: Test B TPR 0.25
    tpr, drops, cis = s1_report([(s0, 0.5), (s1.sample(frac=1, random_state=0), 0.5)], meta, n_boot=300)
    b = tpr.set_index("set").loc["Test B"]
    assert b["tpr"] == pytest.approx(0.5) and b["sd"] == pytest.approx(np.std([0.75, 0.25], ddof=1)) and b["seeds"] == 2
    assert drops.set_index("comparison").loc["Test A → Test B", "diff"] == pytest.approx(0.5)
    # Same essays, same resampling: a model compared with itself differs by exactly 0.
    same = drop_difference(cis, cis)
    assert same == {"diff": 0.0, "lo": 0.0, "hi": 0.0}
    _, _, better = s1_report([(s0, 0.5)], meta, n_boot=300)   # loses 0.25 instead of 0.5
    diff = drop_difference(better, cis)
    assert diff["diff"] == pytest.approx(0.25) and diff["lo"] <= 0.25 <= diff["hi"]
    other, other_meta = _scores([1] * 39)
    _, _, mismatch = s1_report([(other, 0.5)], other_meta, n_boot=50)
    with pytest.raises(ValueError, match="different essays"):
        drop_difference(mismatch, cis)
    with pytest.raises(ValueError, match="different essays"):
        s1_report([(s0, 0.5), (other, 0.5)], meta, n_boot=50)
