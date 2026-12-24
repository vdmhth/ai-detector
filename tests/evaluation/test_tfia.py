import numpy as np
import pandas as pd
import pytest

from src.evaluation.tfia import nearest_neighbour, scores, tfia_checkpoint, tfia_summary, top_k
from src.models.deberta import knn_scores


def _unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_nearest_neighbour_shares_per_family():
    index = _unit(np.array([[1, 0], [0, 1]], dtype=float))                 # row 0 human, row 1 AI
    test = _unit(np.array([[0.1, 1], [1, 0.2], [0.2, 1], [1, 0.1]], dtype=float))
    arrays = {"index": index, "index_y": np.array([0, 1]), "test/z": test,
              "test/table": np.array(["ai", "ai", "ai", "human"]), "test/id": np.array(["a", "b", "c", "h"]),
              "test/family": np.array(["llama_8b", "llama_8b", "qwen_9b", "human"]), "test/y": np.array([1, 1, 1, 0])}
    out = nearest_neighbour(arrays).set_index("family")
    assert out.loc["llama_8b", "nn_ai"] == 0.5 and out.loc["llama_8b", "n"] == 2   # one of two lands next to the human
    assert out.loc["qwen_9b", "nn_ai"] == 1.0 and out.loc["human", "nn_ai"] == 0.0


def test_fast_scores_equal_knn_scores_on_the_extended_index():
    rng = np.random.default_rng(0)
    index, index_y = _unit(rng.normal(size=(300, 16))), rng.integers(0, 2, 300)
    queries, extra = _unit(rng.normal(size=(50, 16))), _unit(rng.normal(size=(20, 16)))
    for k, n in ((10, 0), (10, 20), (50, 5), (400, 20)):
        k_used = min(k, 300)
        fast = scores(top_k(queries, index, index_y, k_used), queries, extra[:n], k_used,
                      (index_y.sum() + n) / (300 + n))
        full = knn_scores(queries, np.concatenate([index, extra[:n]]), np.r_[index_y, np.ones(n, int)], k_used)
        np.testing.assert_allclose(fast, full, atol=1e-5)


def _arrays(rng):
    """Human and seen-AI clusters in the index; the new family `fam` sits apart, so it is missed until its support
    is added. Test A holds seen AI (`daigt_ai`), Test B holds `fam`; the humans are shared."""
    human_c, ai_c, new_c = np.eye(8)[0], np.eye(8)[1], np.eye(8)[2]
    cloud = lambda c, n: _unit(c + 0.25 * rng.normal(size=(n, 8)))
    arrays = {"index": np.concatenate([cloud(human_c, 200), cloud(ai_c, 200)]), "index_y": np.r_[np.zeros(200), np.ones(200)],
              "k": np.int64(20)}
    humans = cloud(human_c, 300)
    parts = {"val": (humans[:200], cloud(ai_c, 50), "daigt_ai"), "test_A": (humans[200:], cloud(ai_c, 150), "daigt_ai"),
             "test_B": (humans[200:], cloud(0.8 * new_c + 0.2 * human_c, 150), "fam")}
    for part, (h, ai, family) in parts.items():
        arrays[f"{part}/z"] = _unit(np.concatenate([h, ai]))
        arrays[f"{part}/id"] = np.array([f"h{i}" for i in range(len(h))] + [f"{part}-{i}" for i in range(len(ai))])
        arrays[f"{part}/table"] = np.array(["human"] * len(h) + ["ai"] * len(ai))
        arrays[f"{part}/family"] = np.array(["human"] * len(h) + [family] * len(ai))
        arrays[f"{part}/y"] = np.r_[np.zeros(len(h)), np.ones(len(ai))].astype(np.int8)
    return arrays


def test_tfia_checkpoint_recovers_the_new_family_and_excludes_support():
    arrays = _arrays(np.random.default_rng(1))
    support = pd.DataFrame([{"set": s, "family": f, "draw": d, "rank": r, "id": f"{part}-{(r + 7 * d) % 150}"}
                            for d in (0, 1) for s, f, part in (("support", "fam", "test_B"),
                                                               ("support_seen", "daigt_ai", "test_A"))
                            for r in range(50)])
    rows = tfia_checkpoint(arrays, support, ns=(0, 10, 50, 100))
    assert set(rows["n"]) == {0, 10, 50} and len(rows) == 2 * 2 * 3          # n = 100 > 50 support rows: skipped
    assert (rows["n_ai"] == 100).all()                                       # 150 - 50 support essays of the draw
    zero = rows[rows["n"] == 0].set_index(["draw", "condition"])["tpr"]
    assert zero[(0, "new")] == zero[(0, "seen")] < 0.5                       # n = 0: same index, family missed
    new50 = rows[(rows["n"] == 50) & (rows["condition"] == "new")]["tpr"]
    seen50 = rows[(rows["n"] == 50) & (rows["condition"] == "seen")]["tpr"]
    assert (new50.to_numpy() > 0.9).all() and (new50.to_numpy() > seen50.to_numpy()).all()
    assert (rows["fpr"] <= 0.05).all() and rows["tpr_A"].between(0.9, 1).all()
    summary = tfia_summary(rows.assign(model="m3_text_knn"))
    s = summary.set_index(["condition", "n"])
    assert s.loc[("new", 50), "runs"] == 2 and s.loc[("new", 0), "gap_recovered"] == 0
    assert s.loc[("new", 50), "gap_recovered"] > 0.8 > s.loc[("seen", 50), "gap_recovered"]
    assert s.loc[("new", 50), "gap"] == pytest.approx(s.loc[("new", 0), "tpr_A"] - s.loc[("new", 0), "tpr"])


def test_tfia_on_an_s3_fold_takes_the_seen_support_from_val():
    arrays = _arrays(np.random.default_rng(1))
    s3 = {k.replace("test_B/", "test/"): v for k, v in arrays.items() if not k.startswith("test_A/")}
    support = pd.DataFrame([{"set": s, "family": f, "draw": 0, "rank": r, "id": f"{part}-{r}"}
                            for s, f, part in (("support", "fam", "test_B"), ("support_seen", "seen", "val"))
                            for r in range(25)])
    rows = tfia_checkpoint(s3, support, ns=(0, 25), ref="val", test="test")
    assert (rows["n_ai"] == 125).all() and len(rows) == 4                    # 150 - 25 support essays
    new = rows[rows["condition"] == "new"].set_index("n")["tpr"]
    assert new[25] > new[0] and rows["tpr_A"].between(0.9, 1).all()         # tpr_A: val AI without the seen support
