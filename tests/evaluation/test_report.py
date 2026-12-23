import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import difference_ci, tpr_ci, verdict
from src.evaluation.report import (drop_difference, h1b_pairs, h1b_report, s1_exports, s1_report, s1_test_c,
                                   s2_runs)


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


def _ai_rows():
    """Two control models, 6 jobs each; one control and one main essay dropped by clean."""
    rows = []
    for control, main in (("llama2_7b", "llama_8b"), ("mistral_7b_v01", "mistral_8b")):
        for k, target in enumerate([150, 300, 325, 500, 525, 900]):
            job = f"{main}-{k}"
            rows.append({"id": job, "model_key": main, "family_role": "main", "paired_job_id": None,
                         "paired_model_key": None, "drop_reasons": ["too_short"] if (main, k) == ("mistral_8b", 5) else [],
                         "n_words_target": target, "n_words": target, "essay_prompt_name": f"p{k % 2}"})
            rows.append({"id": f"{control}-{k}", "model_key": control, "family_role": "control", "paired_job_id": job,
                         "paired_model_key": main, "drop_reasons": ["emoji"] if (control, k) == ("llama2_7b", 0) else [],
                         "n_words_target": target, "n_words": 400, "essay_prompt_name": f"p{k % 2}"})
    return pd.DataFrame(rows)


def test_h1b_pairs_keeps_jobs_valid_on_both_sides_and_bands_targets():
    pairs, filters = h1b_pairs(_ai_rows())
    f = filters.set_index("control_model")
    assert f.loc["llama2_7b", ["jobs", "old_dropped", "new_dropped", "valid_pairs"]].tolist() == [6, 1, 0, 5]
    assert f.loc["mistral_7b_v01", ["jobs", "old_dropped", "new_dropped", "valid_pairs"]].tolist() == [6, 0, 1, 5]
    assert "llama2_7b-0" not in set(pairs["control_id"]) and "mistral_8b-5" not in set(pairs["main_id"])
    band = pairs.set_index("control_id")["band"]
    assert [band[f"mistral_7b_v01-{k}"] for k in range(5)] == ["≤ 300", "≤ 300", "325–500", "325–500", "≥ 525"]
    row = pairs.set_index("control_id").loc["llama2_7b-5"]
    assert row["main_id"] == "llama_8b-5" and row["words_old"] == 400 and row["words_new"] == 900
    broken = _ai_rows()
    broken.loc[broken["id"] == "llama2_7b-1", "paired_model_key"] = "qwen_9b"
    with pytest.raises(ValueError, match="paired_model_key"):
        h1b_pairs(broken)
    broken = _ai_rows()
    broken.loc[broken["id"] == "llama2_7b-1", "paired_job_id"] = "nope"
    with pytest.raises(ValueError, match="no main-model essay"):
        h1b_pairs(broken)


def _h1b_scores(pairs, old_hits, new_hits):
    rows = [{"part": "test_C", "id": i, "y": 1, "family": m, "score": float(h)}
            for i, m, h in zip(pairs["control_id"], pairs["control_model"], old_hits)]
    rows += [{"part": "test_B", "id": i, "y": 1, "family": m, "score": float(h)}
             for i, m, h in zip(pairs["main_id"], pairs["main_model"], new_hits)]
    rows.append({"part": "test_C", "id": "h0", "y": 0, "family": "human", "score": 0.0})
    return pd.DataFrame(rows)


def test_h1b_report_pairs_jobs_and_averages_seeds():
    pairs, _ = h1b_pairs(_ai_rows())
    n = len(pairs)
    old = np.ones(n)                                   # every old-model essay detected
    new0, new1 = np.r_[np.ones(n - 4), np.zeros(4)], np.r_[np.zeros(4), np.ones(n - 4)]
    report = h1b_report([(_h1b_scores(pairs, old, new0), 0.5), (_h1b_scores(pairs, old, new1), 0.5)], pairs, n_boot=300)
    llama = report[report["control_model"] == "llama2_7b"].set_index("band")
    assert set(llama.index) == {"all", "≤ 300", "325–500", "≥ 525"}
    assert llama.loc["all", "jobs"] == 5 and llama.loc["all", "tpr_old"] == 1.0
    assert llama.loc["all", "seeds"] == 2 and llama.loc["all", "main_model"] == "llama_8b"
    assert llama.loc["≥ 525", "words_old"] == 400 and llama.loc["≥ 525", "words_new"] == pytest.approx(712.5)
    # Old and new scored identically: the paired difference is exactly 0 in every resample.
    same = h1b_report([(_h1b_scores(pairs, new0, new0), 0.5)], pairs, n_boot=300).set_index(["control_model", "band"])
    assert (same["diff"] == 0).all() and (same["lo"] == 0).all() and (same["hi"] == 0).all()
    # Every old essay detected, no new one: supported with the CI above 0.
    clear = h1b_report([(_h1b_scores(pairs, old, np.zeros(n)), 0.5)], pairs, n_boot=300).set_index(["control_model", "band"])
    assert clear.loc[("mistral_7b_v01", "all"), "diff"] == 1.0 and clear.loc[("mistral_7b_v01", "all"), "verdict"] == "supported"
    with pytest.raises(ValueError, match="not scored"):
        h1b_report([(_h1b_scores(pairs, old, new0).iloc[1:], 0.5)], pairs, n_boot=50)


def _export(folder, name, calibration, scores, test_c=None):
    """A checkpoint export like dl-infer-s1 writes it, optionally with Test C scores like src.evaluation.score."""
    import json
    d = folder / name
    d.mkdir(parents=True)
    scores.to_parquet(d / "scores.parquet", index=False)
    (d / "calibration.json").write_text(json.dumps(calibration))
    results = [{"method": m, "part": "val", "family": "all", "tpr": 1.0} for m in calibration if m != "target_fpr"]
    (d / "replay.json").write_text(json.dumps({"results": results}))
    if test_c is not None:
        (d / "test_C").mkdir()
        test_c.to_parquet(d / "test_C" / "scores.parquet", index=False)
        (d / "test_C" / "score.json").write_text(json.dumps({"calibration": {k: v + 1e-7 for k, v in calibration.items()}}))


def test_s1_exports_and_test_c_loaders(tmp_path):
    rows = pd.DataFrame({"part": ["val", "test_B", "test_B"], "id": ["h", "b1", "h"], "family": ["human", "llama_8b", "human"],
                         "y": [0, 1, 0], "score": [0.1, 0.9, 0.2], "knn_score": [0.3, 0.7, 0.1]})
    test_c = pd.DataFrame({"part": ["test_C", "test_C"], "id": ["c1", "h"], "family": ["llama2_7b", "human"], "y": [1, 0],
                           "score": [0.8, 0.1], "knn_score": [0.6, 0.2]})
    _export(tmp_path, "m3_text_deberta-v3-base_s0", {"softmax": 0.5, "knn": 0.4, "target_fpr": 0.01}, rows, test_c)
    _export(tmp_path, "m3_text_deberta-v3-base_s1", {"softmax": 0.5, "knn": 0.4, "target_fpr": 0.01}, rows)
    _export(tmp_path, "m0_tfidf_logreg_s0", {"softmax": 0.5, "target_fpr": 0.01}, rows.drop(columns="knn_score"))
    runs, replays = s1_exports(tmp_path)
    assert {m: len(r) for m, r in runs.items()} == {"m0_tfidf_logreg": 1, "m3_text": 2, "m3_text_knn": 2}
    knn_scores, knn_tau = runs["m3_text_knn"][0]
    assert knn_tau == 0.4 and knn_scores["score"].tolist() == [0.3, 0.7, 0.1]
    assert set(replays["m3_text_knn"][0]["method"]) == {"knn"}
    tc_runs, taus = s1_test_c(tmp_path)
    assert list(tc_runs) == ["m3_text", "m3_text_knn"] and len(tc_runs["m3_text"]) == 1   # only seed 0 has Test C
    rows_c, tau = tc_runs["m3_text_knn"][0]
    assert tau == 0.4 and sorted(rows_c["part"].unique()) == ["test_B", "test_C"]
    assert rows_c.set_index("id").loc["c1", "score"] == 0.6
    assert (taus["tau_test_C"] - taus["tau_S1"]).abs().max() == pytest.approx(1e-7)
    w = tmp_path / "m3_text_deberta-v3-base_s1" / "test_W"                 # llama_3b scored the same way
    w.mkdir()
    test_c.assign(part="test_W", family=["llama_3b", "human"]).to_parquet(w / "scores.parquet", index=False)
    (w / "score.json").write_text('{"calibration": {"softmax": 0.5, "knn": 0.4}}')
    w_runs, w_taus = s1_test_c(tmp_path, "test_W")
    assert list(w_runs) == ["m3_text", "m3_text_knn"] and len(w_runs["m3_text"]) == 1      # only seed 1 has test_W
    assert sorted(w_runs["m3_text"][0][0]["part"].unique()) == ["test_B", "test_W"] and "tau_test_W" in w_taus


def _s3_run(folder, model, tau, tpr):
    """An S3 fold `all` result JSON (only the fields s2_runs reads)."""
    import json
    folder.mkdir(parents=True, exist_ok=True)
    results = [{"fold": "all", "part": "test", "family": "all", "tpr": tpr, "fpr": 0.01}]
    (folder / f"S3_{model}.json").write_text(json.dumps({"model": model, "tau": {"all": tau}, "results": results}))


def _s2_job(folder, calibration, knn=False):
    """An S2 job's Test A scores like src.evaluation.score writes them."""
    import json
    d = folder / "test_A"
    d.mkdir(parents=True)
    pd.DataFrame({"part": "test_A", "id": ["a", "h"], "family": ["daigt_ai", "human"], "y": [1, 0], "score": [0.9, 0.1],
                  **({"knn_score": [0.7, 0.0]} if knn else {})}).to_parquet(d / "scores.parquet", index=False)
    (d / "score.json").write_text(json.dumps({"calibration": calibration}))


def test_s2_runs_reads_kept_and_retrained_jobs(tmp_path):
    s2, s3 = tmp_path / "S2", tmp_path / "S3"
    _s3_run(s3 / "s3_m2_s0_all", "m2_logprob_cnn_olmo2_1b_s0", 0.5, 0.9)                  # kept checkpoint
    _s2_job(s2 / "s2_m2_s0", {"softmax": 0.5, "target_fpr": 0.01})
    _s2_job(s2 / "s2_m3_text_s1", {"softmax": 0.2, "knn": 0.0, "target_fpr": 0.01}, knn=True)   # retrained
    for model, tau in (("m3_text_deberta-v3-base_s1", 0.2), ("m3_text_deberta-v3-base_knn_s1", 0.0)):
        _s3_run(s3 / "s3_m3_text_s1_all", model, tau, 0.99)
        _s3_run(s2 / "s2_m3_text_s1", model, tau, 0.98)
    runs, taus = s2_runs(s2, s3)
    assert {m: len(r) for m, r in runs.items()} == {"m2_logprob_cnn": 1, "m3_text": 1, "m3_text_knn": 1}
    rows, tau = runs["m3_text_knn"][0]
    assert tau == 0.0 and rows["score"].tolist() == [0.7, 0.0]
    t = taus.set_index("model")
    assert not t.loc["m2_logprob_cnn", "retrained"] and t.loc["m2_logprob_cnn", "tpr_S3_test"] == 0.9
    assert t.loc["m3_text", "retrained"] and t.loc["m3_text", "tpr_S3_test"] == 0.98       # the retrained run's own
    assert (taus["tau_S2"] == taus["tau_S3_run"]).all() and (taus["tau_S3_run"] == taus["tau_S3_collected"]).all()
