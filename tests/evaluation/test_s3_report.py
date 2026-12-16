import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.s3_report import coverage, h2c_drops, paired_gain, read_s3, s3_report


def _rows(fold, ai_hits, family, part="test"):
    """10 humans (score 0) and one AI essay per entry of `ai_hits` (score 1 = above tau 0.5)."""
    rows = [{"fold": fold, "part": part, "table": "human", "id": f"h{k}", "family": "human", "y": 0, "score": 0.0}
            for k in range(10)]
    rows += [{"fold": fold, "part": part, "table": "ai", "id": f"{fold}-{k}", "y": 1, "score": float(h),
              "family": family[k] if isinstance(family, list) else family} for k, h in enumerate(ai_hits)]
    return rows


def _write_run(directory, stem, model, folds):
    """One run like the GPU jobs write it: S3_<stem>.json with tau per fold + scores/S3_<stem>.parquet."""
    (directory / "scores").mkdir(parents=True, exist_ok=True)
    rows = [r for fold, (hits, family) in folds.items() for r in _rows(fold, hits, family)]
    rows += [r | {"part": "val"} for r in _rows(next(iter(folds)), [1, 0], "x")]   # val rows must be ignored
    pd.DataFrame(rows).to_parquet(directory / "scores" / f"S3_{stem}.parquet", index=False)
    (directory / f"S3_{stem}.json").write_text(json.dumps({"model": model, "tau": {f: 0.5 for f in folds}}))
    return directory / f"S3_{stem}.json"


HALF = [1] * 5 + [0] * 5
UNSEEN = ([1] * 4 + [0] * 4, ["deepseek_flash"] * 4 + ["llama_3b"] * 4)


def _runs(tmp_path):
    paths = []
    for seed in (0, 1):   # fusion: fold fa all detected, fb half -> LOFO mean 0.75
        for fold, folds in (("fa", {"fa": ([1] * 10, "gemma")}), ("fb", {"fb": (HALF, "qwen")}), ("all", {"all": UNSEEN})):
            paths.append(_write_run(tmp_path / f"fusion_s{seed}_{fold}", "m3_fusion_x", f"m3_fusion_x_s{seed}", folds))
    # text, seed 0 in one run holding every fold: half detected everywhere -> LOFO mean 0.5
    paths.append(_write_run(tmp_path / "text_s0", "m3_text_x", "m3_text_x_s0",
                            {"fa": (HALF, "gemma"), "fb": (HALF, "qwen"), "all": UNSEEN}))
    # text, seed 1 ran only fold fa (time ran out): left out of every table
    paths.append(_write_run(tmp_path / "text_s1_fa", "m3_text_x", "m3_text_x_s1", {"fa": ([0] * 10, "gemma")}))
    return paths


def test_read_s3_parses_runs_and_rejects_duplicates(tmp_path):
    paths = _runs(tmp_path)
    scores = read_s3(paths)
    assert set(scores["model"]) == {"m3_fusion_x", "m3_text_x"} and set(scores["seed"]) == {0, 1}
    assert (scores["tau"] == 0.5).all()
    old = _write_run(tmp_path / "old", "m0_old", "m0_old", {"fa": (HALF, "gemma")})   # no seed suffix -> seed 0
    assert set(read_s3([old])["seed"]) == {0}
    with pytest.raises(ValueError, match="scored twice"):
        read_s3([paths[0], paths[0]])


def test_s3_report_lofo_mean_unseen_and_partial_seeds(tmp_path):
    scores = read_s3(_runs(tmp_path))
    cov = coverage(scores).set_index(["model", "seed"])
    assert cov.loc[("m3_text_x", 1), "used"] == False and cov.loc[("m3_fusion_x", 1), "used"] == True  # noqa: E712
    table, cis = s3_report(scores, n_boot=500)
    t = table.set_index(["model", "set"])
    assert t.loc[("m3_fusion_x", "fa"), "tpr"] == 1.0 and t.loc[("m3_fusion_x", "fb"), "tpr"] == 0.5
    assert t.loc[("m3_fusion_x", "LOFO mean"), "tpr"] == pytest.approx(0.75)
    assert t.loc[("m3_fusion_x", "LOFO mean"), "seeds"] == 2 and t.loc[("m3_fusion_x", "LOFO mean"), "sd"] == 0
    assert t.loc[("m3_text_x", "LOFO mean"), "tpr"] == pytest.approx(0.5) and t.loc[("m3_text_x", "fa"), "seeds"] == 1
    assert t.loc[("m3_fusion_x", "all → deepseek_flash"), "tpr"] == 1.0
    assert t.loc[("m3_fusion_x", "all → llama_3b"), "tpr"] == 0.0
    assert t.loc[("m3_fusion_x", "fa"), "fpr"] == 0.0 and t.loc[("m3_fusion_x", "fa"), "auroc"] == 1.0
    lofo = t.loc[("m3_fusion_x", "LOFO mean")]
    assert lofo["lo"] <= 0.75 <= lofo["hi"] and lofo["n_ai"] == 20


def test_paired_gain_h2a(tmp_path):
    table, cis = s3_report(read_s3(_runs(tmp_path)), n_boot=500)
    gain = paired_gain(cis, "m3_fusion_x", "m3_text_x")
    assert gain["diff"] == pytest.approx(0.25) and 0 < gain["lo"] <= 0.25 <= gain["hi"]
    assert gain["verdict"] == "supported"
    same = paired_gain(cis, "m3_text_x", "m3_text_x")
    assert same["diff"] == 0 and same["lo"] == 0 and same["hi"] == 0 and same["verdict"] == "not supported"
    assert paired_gain(cis, "m3_fusion_x", "m3_text_x", threshold=0.5)["verdict"] == "partially supported"
    cis[("m3_text_x", "LOFO mean")]["ids"] = cis[("m3_text_x", "LOFO mean")]["ids"][::-1]
    with pytest.raises(ValueError, match="different essays"):
        paired_gain(cis, "m3_fusion_x", "m3_text_x")


def _s4(model, scenario, ai_hits, human_hits, seed=0):
    """Two folds; every AI essay a0..a5 and human h0..h3 is in exactly one fold's test, as in S4 / S4C."""
    rows = []
    for k, h in enumerate(ai_hits):
        rows.append({"fold": f"p{k % 2}", "part": "test", "table": "ai", "id": f"a{k}", "family": "qwen_9b", "y": 1,
                     "score": float(h)})
    for k, h in enumerate(human_hits):
        rows.append({"fold": f"p{k % 2}", "part": "test", "table": "human", "id": f"h{k}", "family": "human", "y": 0,
                     "score": float(h)})
    rows.append({"fold": "p0", "part": "val", "table": "human", "id": "v0", "family": "human", "y": 0, "score": 1.0})
    return pd.DataFrame(rows).assign(model=model, seed=seed, tau=0.5, scenario=scenario)


def test_h2c_drops_are_paired_over_essays():
    scores = pd.concat([
        _s4("m0_tfidf_logreg", "S4C", [1] * 6, [0] * 4), _s4("m0_tfidf_logreg", "S4", [1, 1, 0, 0, 0, 0], [1, 1, 0, 0]),
        _s4("m3_text", "S4C", [1] * 6, [0] * 4), _s4("m3_text", "S4", [1, 1, 1, 1, 1, 0], [0] * 4),
        _s4("m3_text", "S4", [1] * 6, [0] * 4, seed=1)])                       # seed 1 has no S4C run: left out
    drops, versus = h2c_drops(scores, n_boot=200)
    d = drops.set_index("model")
    assert d.loc["m0_tfidf_logreg", "tpr_drop"] == pytest.approx(4 / 6) and d.loc["m0_tfidf_logreg", "fpr_rise"] == 0.5
    assert d.loc["m3_text", "tpr_drop"] == pytest.approx(1 / 6) and d.loc["m3_text", "seeds"] == 1
    v = versus.set_index("model").loc["m3_text"]
    assert v["diff"] == pytest.approx(0.5) and v["lo"] > 0 and bool(v["ref_drops_more"])
    with pytest.raises(ValueError, match="test different essays"):
        h2c_drops(pd.concat([_s4("m", "S4C", [1] * 6, [0] * 4), _s4("m", "S4", [1] * 5, [0] * 4)]))
