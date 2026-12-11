import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import difference_ci, tpr_ci, verdict
from src.evaluation.report import s1_report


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
    tpr, drops = s1_report(pd.DataFrame(rows), 0.5, pd.DataFrame(meta), n_boot=300)
    got = tpr.set_index("set")["tpr"]
    assert got["Test A"] == 1.0 and got["Test A on-topic"] == 1.0 and got["Test B"] == 0.5
    assert got["Test B prompt-balanced"] == 0.5 and got["Test B qwen_9b"] == 0.5
    assert drops.set_index("comparison").loc["Test A → Test B", "verdict"] == "supported"
