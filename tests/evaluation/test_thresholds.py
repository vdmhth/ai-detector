import numpy as np
import pandas as pd
import pytest

from src.evaluation.thresholds import subgroup_fpr, threshold_checks, wilson


def test_threshold_checks_val_loose_and_oracle():
    val = np.arange(100.0)                         # 0 .. 99: val-1% tau = 99, val-5% tau = 95
    test_h = np.arange(100.0) + 2                  # shifted up: the val tau lets more humans through on test
    test_ai = np.array([90, 96, 98, 100.5, 200])
    out = threshold_checks(val, test_h, test_ai, tau=99)
    assert out["tau_check"] == 99
    assert out["fpr"] == pytest.approx(0.02) and out["tpr"] == pytest.approx(0.4)
    assert out["fpr_val5"] == pytest.approx(0.06) and out["tpr_val5"] == pytest.approx(0.8)
    assert out["fpr_oracle"] <= 0.01 and out["tpr_oracle"] == pytest.approx(0.2)


def test_wilson_and_subgroups():
    lo, hi = wilson(0, 100)
    assert lo == pytest.approx(0, abs=1e-12) and 0 < hi < 0.05
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi
    humans = pd.DataFrame({"id": ["a", "b", "c", "a", "b", "c"], "seed": [0, 0, 0, 1, 1, 1],
                           "prompt": ["p", "p", "q"] * 2, "flag": [1, 0, 0, 1, 1, 0]})
    rows = {r["prompt"]: r for r in subgroup_fpr(humans, "prompt")}
    assert rows["p"]["n"] == 2 and rows["p"]["fpr"] == pytest.approx(0.75) and rows["q"]["fpr"] == 0
