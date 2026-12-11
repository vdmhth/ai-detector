import pandas as pd
import pytest

from src.eda.compare import features
from src.evaluation.metrics import evaluate, threshold_at_fpr
from src.evaluation.drift import run_s1


def test_threshold_keeps_validation_fpr_at_most_target():
    humans = [i / 1000 for i in range(1000)]
    tau = threshold_at_fpr(humans, 0.01)
    assert sum(h > tau for h in humans) <= 10
    assert evaluate([0, 0, 1, 1], [0.1, 0.995, 0.999, 0.2], tau) == {
        "n_ai": 2, "n_human": 2, "auroc": 0.75, "tpr": 0.5, "fpr": 0.5}


class KeywordModel:
    """Scores 1 when the text contains 'robot': a stand-in detector for the runner test."""
    name = "keyword"

    def fit(self, train):
        self.fitted_on = len(train)
        return self

    def score(self, texts):
        return [1.0 if "robot" in t else 0.0 for t in texts]


def test_run_s1_uses_val_threshold_and_reports_each_family():
    rows = [("train", "daigt", "t1", "ai", "daigt_ai"), ("train", "daigt", "t2", "human", "daigt_human"),
            ("val", "human", "h1", "human", "human"), ("val", "daigt", "v1", "ai", "daigt_ai"),
            ("test_A", "human", "h2", "human", "human"), ("test_A", "daigt", "a1", "ai", "daigt_ai"),
            ("test_B", "human", "h2", "human", "human"), ("test_B", "ai", "q1", "ai", "qwen_9b"),
            ("test_B", "ai", "l1", "ai", "llama_8b")]
    assignments = pd.DataFrame([{"scenario": "S1", "fold": None, "part": p, "table": t, "id": i, "label": lab,
                                 "family": f} for p, t, i, lab, f in rows])
    texts = {("daigt", "t1"): "robot", ("daigt", "t2"): "kid", ("human", "h1"): "kid", ("daigt", "v1"): "robot",
             ("human", "h2"): "kid", ("daigt", "a1"): "robot", ("ai", "q1"): "plain", ("ai", "l1"): "robot"}
    model = KeywordModel()
    metrics, scores = run_s1(model, assignments, texts, typo_rate=None)
    assert model.fitted_on == 2 and len(scores) == 7
    got = {(r["part"], r["family"]): r for r in metrics["results"]}
    assert got[("test_A", "all")]["tpr"] == 1.0
    assert got[("test_B", "qwen_9b")]["tpr"] == 0.0 and got[("test_B", "llama_8b")]["tpr"] == 1.0
    assert got[("test_B", "all")]["tpr"] == 0.5
    # Typo copies of Test A / Test B: every word of 3+ letters changes at rate 1, so "robot" is no longer found.
    metrics, scores = run_s1(KeywordModel(), assignments, texts, typo_rate=1.0)
    assert len(scores) == 7 + 2 + 3
    got = {(r["part"], r["family"]): r for r in metrics["results"]}
    assert got[("test_A_typos", "all")]["tpr"] == 0.0 and got[("test_B_typos", "llama_8b")]["tpr"] == 0.0


def test_eda_features():
    f = features("I like cats. Cats are great, and dogs too!\n\nShort one.")
    assert f["n_words"] == 11 and f["n_paragraphs"] == 2
    assert f["sent_len_mean"] == pytest.approx(11 / 3)


def test_run_s1_lets_the_model_select_on_val_before_scoring(tmp_path):
    class Selecting(KeywordModel):
        def select(self, val):
            self.selected_on = sorted(val["id"])

        def score(self, texts):
            assert hasattr(self, "selected_on"), "select must run before scoring"
            assert self.saved == tmp_path / "S1" / self.name
            return super().score(texts)

        def save(self, path):
            assert self.selected_on == ["h1", "v1"]
            self.saved = path

    rows = [("train", "daigt", "t1", "ai"), ("train", "daigt", "t2", "human"), ("val", "human", "h1", "human"),
            ("val", "daigt", "v1", "ai"), ("test_A", "human", "h2", "human"), ("test_A", "daigt", "a1", "ai"),
            ("test_B", "human", "h2", "human"), ("test_B", "ai", "q1", "ai")]
    assignments = pd.DataFrame([{"scenario": "S1", "fold": None, "part": p, "table": t, "id": i, "label": lab,
                                 "family": lab} for p, t, i, lab in rows])
    texts = {(t, i): "robot" if lab == "ai" else "kid" for _, t, i, lab in rows}
    model = Selecting()
    model.checkpoint_dir = tmp_path
    run_s1(model, assignments, texts, typo_rate=None)
    assert model.selected_on == ["h1", "v1"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_metrics_reject_nonfinite_scores_and_thresholds(bad):
    from src.evaluation.metrics import tpr_ci
    with pytest.raises(ValueError, match="scores contain"):
        threshold_at_fpr([0.1, bad])
    with pytest.raises(ValueError, match="scores contain"):
        evaluate([0, 1], [0.1, bad], 0.5)
    with pytest.raises(ValueError, match="threshold must be finite"):
        evaluate([0, 1], [0.1, 0.9], bad)
    with pytest.raises(ValueError, match="scores contain"):
        tpr_ci([0.9, bad], 0.5)
    with pytest.raises(ValueError, match="threshold must be finite"):
        tpr_ci([0.9], bad)
