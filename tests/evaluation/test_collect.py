import io
import json
import zipfile

import pandas as pd
import pytest

from src.evaluation.collect import collect, plan


def _parquet(frame):
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def _scores(score):
    return pd.DataFrame({"part": ["val", "test_B"], "table": ["human", "ai"], "id": ["h1", "a1"], "y": [0, 1],
                         "family": ["human", "qwen_9b"], "score": score})


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data if isinstance(data, bytes) else data.encode())
    return path


def _run_all(tmp_path):
    job = "S3/s3_m2_s0_qwen_9b"
    return _zip(tmp_path / "run_all.zip", {
        f"{job}/S3_m2_logprob_cnn_olmo2_1b_s0.json": json.dumps({"model": "m2_logprob_cnn_olmo2_1b_s0"}),
        f"{job}/scores/S3_m2_logprob_cnn_olmo2_1b_s0.parquet": b"parquet",
        f"{job}/replay_qwen_9b.json": "{}",
        "S3/s3_m1_s0_all/S3_m1_binoculars_olmo2_1b.json": "{}",            # replay missing
        "test_C/m3_text_s0/score.json": json.dumps({"calibration": {"softmax": 0.30, "knn": 0.20}}),
        "test_C/m3_text_s0/scores.parquet": b"parquet",
        "logprob/olmo2_1b/shard-0024.npz": b"npz",
        "logprob/olmo2_1b/meta.json": '{"pair": "olmo2_1b"}',
        "jobs.csv": "job,status\ns3_m2_s0_qwen_9b,OK\ns3_m3_text_s2_all,SKIPPED (time)\n",
        "logs/s3_m2_s0_qwen_9b.log": "done",
    })


def test_collect_places_files_and_reports_checks(tmp_path):
    root = tmp_path / "repo"
    (root / "data/results/S1/m3_text_s0").mkdir(parents=True)
    (root / "data/results/S1/m3_text_s0/calibration.json").write_text(json.dumps({"softmax": 0.30, "knn": 0.25}))
    (root / "data/processed/logprob/olmo2_1b").mkdir(parents=True)
    (root / "data/processed/logprob/olmo2_1b/meta.json").write_text('{"pair": "olmo2_1b"}')
    written, unchanged, report = collect(_run_all(tmp_path), root)
    assert (root / "data/results/S3/s3_m2_s0_qwen_9b/replay_qwen_9b.json").exists()
    assert (root / "data/results/S1/m3_text_s0/test_C/scores.parquet").read_bytes() == b"parquet"
    assert (root / "data/processed/logprob/olmo2_1b/shard-0024.npz").exists()
    assert (root / "data/results/kaggle/run_all/logs/s3_m2_s0_qwen_9b.log").exists()
    assert unchanged == 1 and len(written) == 9                       # the identical meta.json is skipped
    assert report["jobs_not_ok"] == [["s3_m3_text_s2_all", "SKIPPED (time)"]]
    assert report["s3_runs_without_replay"] == ["s3_m1_s0_all"]
    assert report["test_C_tau"][0]["max_abs_diff_vs_S1"] == pytest.approx(0.05)
    assert collect(tmp_path / "run_all.zip", root)[:2] == ([], 10)     # running it again changes nothing
    score_w = _zip(tmp_path / "score_w.zip", {"test_W/m3_text_s0/score.json": json.dumps({"calibration": {"softmax": 0.30}}),
                                              "test_W/m3_text_s0/scores.parquet": b"w"})
    tau = collect(score_w, root)[2]["test_C_tau"]
    assert (root / "data/results/S1/m3_text_s0/test_W/scores.parquet").read_bytes() == b"w"
    assert tau[0]["part"] == "test_W" and tau[0]["max_abs_diff_vs_S1"] == pytest.approx(0)
    assert collect(_zip(tmp_path / "s.zip", {"tfia_s3/s3_m3_text_s0_qwen_9b.npz": b"z"}), root)[0] == [
        root / "data/results/tfia_s3/s3_m3_text_s0_qwen_9b.npz"]
    s4 = collect(_zip(tmp_path / "s4.zip", {"S4C/s4c_m2_s0_p1/S4C_m2_s0.json": "{}", "S4/s4_m2_s0_p0/S4_m2_s0.json": "{}",
                                            "S4/s4_m2_s0_p0/replay_p0.json": "{}"}), root)
    assert (root / "data/results/S4C/s4c_m2_s0_p1/S4C_m2_s0.json").exists()
    assert s4[2]["s3_runs_without_replay"] == ["s4c_m2_s0_p1"]
    s2 = collect(_zip(tmp_path / "s2.zip", {
        "S2/s2_m2_s1/source.json": '{"s3_job": "s3_m2_s1_all"}', "S2/s2_m2_s1/test_A/score.json": "{}",
        "S2/s2_m4_s0/S3_m4_lora_SmolLM2-1.7B_s0.json": "{}", "S2/s2_m4_s0/test_A/score.json": "{}",   # replay missing
        "S2/s2_m3_text_s1/S3_m3_text_deberta-v3-base_s1.json": "{}", "S2/s2_m3_text_s1/replay_all.json": "{}"}), root)
    assert (root / "data/results/S2/s2_m2_s1/test_A/score.json").exists()
    assert s2[2]["s3_runs_without_replay"] == ["s2_m4_s0"] and s2[2]["test_C_tau"] == []
    tfia = _zip(tmp_path / "tfia_embed.zip", {"tfia/m3_text_s0.npz": b"npz",
                                              "tfia/jobs.csv": "checkpoint,status\nm3_text_s0,OK\nm3_text_s1,FAIL x\n"})
    assert collect(tfia, root)[2]["jobs_not_ok"] == [["m3_text_s1", "FAIL x"]]
    assert (root / "data/results/tfia/m3_text_s0.npz").read_bytes() == b"npz"


def test_collect_refuses_conflicts_and_unsafe_paths(tmp_path):
    root = tmp_path / "repo"
    (root / "data/processed/logprob/olmo2_1b").mkdir(parents=True)
    (root / "data/processed/logprob/olmo2_1b/meta.json").write_text('{"pair": "other"}')
    with pytest.raises(FileExistsError, match="nothing written"):
        collect(_run_all(tmp_path), root)
    assert not (root / "data/results").exists()
    with pytest.raises(ValueError, match="unsafe path"):
        plan(_zip(tmp_path / "bad.zip", {"S3/../../evil.txt": "x"}), root)


def test_supcon_run_becomes_an_s1_export(tmp_path):
    run = "S1/s1_m3_text_supcon-binary_s0"
    name, knn = "m3_text_deberta-v3-base_supcon-binary_s0", "m3_text_deberta-v3-base_supcon-binary_knn_s0"
    archive = _zip(tmp_path / "supcon_s1.zip", {
        f"{run}/S1_{name}.json": json.dumps({"model": name, "tau": 0.4, "target_fpr": 0.01}),
        f"{run}/S1_{knn}.json": json.dumps({"model": knn, "tau": 0.6, "target_fpr": 0.01}),
        f"{run}/scores/S1_{name}.parquet": _parquet(_scores([0.1, 0.9])),
        f"{run}/scores/S1_{knn}.parquet": _parquet(_scores([0.2, 0.8]).iloc[::-1]),   # other row order
        f"{run}/replay.json": '{"verified": true}',
        f"{run}/run.json": "{}",
    })
    files = plan(archive, tmp_path)
    folder = tmp_path / "data/results/S1_supcon" / name
    assert json.loads(files[folder / "calibration.json"]) == {"softmax": 0.4, "target_fpr": 0.01, "knn": 0.6}
    scores = pd.read_parquet(io.BytesIO(files[folder / "scores.parquet"])).set_index("id")
    assert scores.loc["a1", "score"] == pytest.approx(0.9) and scores.loc["a1", "knn_score"] == pytest.approx(0.8)
    assert folder / "replay.json" in files and folder / "run.json" in files


def test_m4_run_becomes_a_regular_s1_export(tmp_path):
    run, name = "S1/s1_m4_s0", "m4_lora_SmolLM2-1.7B_s0"
    archive = _zip(tmp_path / "m4.zip", {
        f"{run}/S1_{name}.json": json.dumps({"model": name, "tau": 0.4, "target_fpr": 0.01}),
        f"{run}/scores/S1_{name}.parquet": _parquet(_scores([0.1, 0.9])),
        f"{run}/replay.json": "{}",
        f"test_C/{name}/score.json": json.dumps({"calibration": {"softmax": 0.4}}),
    })
    written, _, report = collect(archive, tmp_path)
    folder = tmp_path / "data/results/S1" / name
    assert json.loads((folder / "calibration.json").read_text()) == {"softmax": 0.4, "target_fpr": 0.01}
    assert (folder / "test_C/score.json").exists() and not (tmp_path / "data/results/S1_supcon").exists()
    assert report["test_C_tau"][0]["max_abs_diff_vs_S1"] == pytest.approx(0)   # tau from the same archive
