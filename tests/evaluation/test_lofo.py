import pandas as pd
import pytest

from src.evaluation.lofo import run_s3


class KeywordModel:
    """Scores 1 when the text contains 'robot'; records the size of every training set."""
    name = "keyword"

    def __init__(self):
        self.fits = []

    def fit(self, train):
        self.fits.append(len(train))
        return self

    def score(self, texts):
        return [1.0 if "robot" in t else 0.0 for t in texts]


def test_run_s3_fits_each_fold_and_averages_lofo_only(tmp_path):
    rows = []
    for fold, train_ai, test_ai in (("qwen_9b", ["l1"], ["q1"]), ("llama_8b", ["q1"], ["l1"]),
                                    ("all", ["q1", "l1"], ["d1", "s1"])):
        rows += [(fold, "train", "human", "c1", "human", "human"), (fold, "val", "human", "h1", "human", "human"),
                 (fold, "test", "human", "h2", "human", "human")]
        rows += [(fold, "train", "ai", i, "ai", {"q": "qwen_9b", "l": "llama_8b"}[i[0]]) for i in train_ai]
        rows += [(fold, "test", "ai", i, "ai", {"q": "qwen_9b", "l": "llama_8b", "d": "deepseek_flash",
                                                "s": "llama_3b"}[i[0]]) for i in test_ai]
    assignments = pd.DataFrame([{"scenario": "S3", "fold": f, "part": p, "table": t, "id": i, "label": lab,
                                 "family": fam} for f, p, t, i, lab, fam in rows])
    texts = {("human", "c1"): "kid", ("human", "h1"): "kid", ("human", "h2"): "kid", ("ai", "q1"): "plain",
             ("ai", "l1"): "robot", ("ai", "d1"): "robot", ("ai", "s1"): "plain"}
    model = KeywordModel()
    model.checkpoint_dir = tmp_path
    saved = []
    model.save = lambda path: saved.append((path, len(model.fits)))
    metrics, scores = run_s3(model, assignments, texts, typo_rate=None)
    assert saved == [(tmp_path / "S3" / model.name / fold, i)
                     for i, fold in enumerate(["all", "llama_8b", "qwen_9b"], 1)]
    assert model.fits == [3, 2, 2]  # folds sorted: all, llama_8b, qwen_9b
    assert set(metrics["tau"]) == {"all", "llama_8b", "qwen_9b"}
    got = {(r["fold"], r["part"], r["family"]): r for r in metrics["results"]}
    assert got[("qwen_9b", "test", "all")]["tpr"] == 0.0 and got[("llama_8b", "test", "all")]["tpr"] == 1.0
    assert ("qwen_9b", "test", "qwen_9b") not in got  # one held-out generator: no duplicate per-family row
    assert got[("all", "test", "deepseek_flash")]["tpr"] == 1.0 and got[("all", "test", "llama_3b")]["tpr"] == 0.0
    assert metrics["lofo_mean"] == {"n_folds": 2, "auroc": 0.75, "tpr": 0.5, "fpr": 0.0}
    assert len(scores) == 3 + 3 + 4  # per fold: val h1 + test h2 + held-out AI (2 in fold all)
    subset = KeywordModel()
    metrics, _ = run_s3(subset, assignments, texts, typo_rate=None, folds=["qwen_9b"])
    assert subset.fits == [2] and set(metrics["tau"]) == {"qwen_9b"}
    assert metrics["lofo_mean"] == {"n_folds": 1, "auroc": 0.5, "tpr": 0.0, "fpr": 0.0}
    with pytest.raises(ValueError, match="Unknown S3 folds"):
        run_s3(KeywordModel(), assignments, texts, folds=["gemma"])
    metrics, scores = run_s3(KeywordModel(), assignments, texts, typo_rate=1.0)
    got = {(r["fold"], r["part"], r["family"]): r for r in metrics["results"]}
    assert got[("llama_8b", "test_typos", "all")]["tpr"] == 0.0  # "robot" changed by a typo
    assert metrics["lofo_mean"]["tpr"] == 0.5  # the average uses the original test part only
