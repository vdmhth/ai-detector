"""CPU smoke tests of M2 / M3 / M4 with tiny randomly initialized models built offline."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.models.logprob import Store, text_key
from src.models.logprob_cnn import M2
from src.models.deberta import M3Fusion, M3Text

AI = [f"moreover it is important to note benefits potential success number {i}" for i in range(24)]
HUMAN = [f"i think its fun because we go there and stuff lol number {i}" for i in range(24)]
TRAIN = pd.DataFrame({"text": AI + HUMAN, "y": [1] * 24 + [0] * 24})


@pytest.fixture(scope="module")
def tokenizer_dir(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    words = sorted({w for t in AI + HUMAN for w in t.split()})
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *words])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                   sep_token="[SEP]")
    path = tmp_path_factory.mktemp("tok")
    fast.save_pretrained(path)
    return path, len(vocab)


@pytest.fixture(scope="module")
def deberta_dir(tokenizer_dir):
    from transformers import DebertaV2Config, DebertaV2Model, PreTrainedTokenizerFast
    path, vocab = tokenizer_dir
    torch.manual_seed(0)
    DebertaV2Model(DebertaV2Config(vocab_size=vocab, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                   intermediate_size=64, max_position_embeddings=64)).save_pretrained(path / "deberta")
    PreTrainedTokenizerFast.from_pretrained(path).save_pretrained(path / "deberta")
    return str(path / "deberta")


@pytest.fixture(scope="module")
def store_dir(tmp_path_factory):
    """Log-prob store where AI essays have higher log-probs (lower Binoculars) than human ones."""
    rng = np.random.default_rng(0)
    texts = AI + HUMAN
    tokens = [rng.normal(1.0 if i < 24 else -1.0, 0.5, size=(8 + i % 5, 6)).astype(np.float16)
              for i in range(len(texts))]
    path = tmp_path_factory.mktemp("store")
    np.savez(path / "shard-0000.npz", keys=np.array([text_key(t) for t in texts]),
             lengths=np.array([len(t) for t in tokens], np.int64),
             binoculars=np.array([0.7 if i < 24 else 1.0 for i in range(len(texts))], np.float32),
             tokens=np.concatenate(tokens))
    return path


def separates(scores):
    return np.mean(scores[:24]) > np.mean(scores[24:])


def test_store_get_and_missing_text(store_dir):
    tokens, doc = Store(store_dir).get([AI[0], HUMAN[0]])
    assert tokens[0].dtype == np.float32 and tokens[0].shape[1] == 6 and doc[0] < doc[1]
    with pytest.raises(KeyError):
        Store(store_dir).get(["not scored"])


def test_m2_learns_logprob_signal(store_dir):
    model = M2(store_dir, epochs=10, batch_size=8, lr=3e-3).fit(TRAIN)
    assert model.name == "m2_logprob_cnn_olmo2_1b_s0"
    assert separates(model.score(TRAIN["text"]))


def test_m3_text_learns_and_names(deberta_dir):
    model = M3Text(deberta_dir, epochs=8, batch_size=8, lr=1e-3).fit(TRAIN)
    assert model.name == "m3_text_deberta_s0"
    scores = model.score(TRAIN["text"])
    assert scores.shape == (48,) and separates(scores)


def test_m3_fusion_trains_m2_first_and_scores(deberta_dir, store_dir):
    model = M3Fusion(deberta_dir, store_dir, epochs=8, batch_size=8, lr=1e-3, m2_epochs=2).fit(TRAIN)
    assert model.name == "m3_fusion_deberta_olmo2_1b_s0"
    assert model.net.lp is model.m2.net.encoder
    assert separates(model.score(TRAIN["text"]))


@pytest.mark.parametrize("fusion,knn", [(False, False), (False, True), (True, False), (True, True)])
def test_m3_checkpoint_roundtrip_offline(deberta_dir, store_dir, tmp_path, fusion, knn, monkeypatch):
    from transformers import AutoModel
    from src.models.deberta import KnnView
    options = dict(epochs=1, batch_size=8, knn=knn, precision="fp32")
    model = (M3Fusion(deberta_dir, store_dir, m2_epochs=1, **options) if fusion
             else M3Text(deberta_dir, **options)).fit(TRAIN)
    if knn:
        model.select(TRAIN)
    expected = model.score(TRAIN.text)
    expected_knn = KnnView(model).fit(TRAIN).score(TRAIN.text) if knn else None
    model.save(tmp_path / "checkpoint")
    # Move the artifact; reject any attempt to fetch the original backbone.
    (tmp_path / "checkpoint").rename(tmp_path / "moved")
    real_load = AutoModel.from_pretrained

    def local_load(path, **kwargs):
        assert str(tmp_path / "moved") in str(path)
        return real_load(path, local_files_only=True, **kwargs)

    monkeypatch.setattr(AutoModel, "from_pretrained", local_load)
    if fusion:
        with pytest.raises(ValueError, match="requires store_dir"):
            M3Text.from_checkpoint(tmp_path / "moved")
    restored = M3Text.from_checkpoint(tmp_path / "moved", store_dir=store_dir if fusion else None)
    assert restored.name == model.name
    np.testing.assert_allclose(restored.score(TRAIN.text), expected, atol=1e-7)
    if knn:
        assert restored.k == model.k
        np.testing.assert_allclose(restored.score_knn(TRAIN.text), expected_knn, atol=1e-7)


def test_m4_lora_learns(tokenizer_dir, tmp_path):
    pytest.importorskip("peft")
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from src.models.llm_lora import M4
    path, vocab = tokenizer_dir
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=vocab, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                 num_key_value_heads=2, intermediate_size=64, max_position_embeddings=64,
                                 pad_token_id=0)).save_pretrained(path / "llama")
    PreTrainedTokenizerFast.from_pretrained(path).save_pretrained(path / "llama")
    model = M4(str(path / "llama"), str(path), epochs=8, batch_size=8, lr=3e-3, head_lr=3e-3).fit(TRAIN)
    assert model.name == "m4_lora_llama_s0"
    assert model.net.model.base_model.model.is_gradient_checkpointing
    assert separates(model.score(TRAIN["text"]))
    from src.models.checkpoint import save, load
    expected = model.score(TRAIN.text)
    save(model, tmp_path / "m4", "m4", "unused")
    restored = load(tmp_path / "m4")
    np.testing.assert_allclose(restored.score(TRAIN.text), expected, atol=1e-7, rtol=0)


def test_supcon_loss_matches_brute_force():
    from src.models.train import supcon_loss
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(6, 4), dim=-1)
    labels = torch.tensor([0, 0, 1, 1, 1, 2])          # the last anchor has no positive and is skipped
    expected = []
    for i in range(5):
        others = [j for j in range(6) if j != i]
        denominator = torch.logsumexp(torch.stack([z[i] @ z[j] / 0.07 for j in others]), 0)
        expected.append(-torch.stack([z[i] @ z[j] / 0.07 - denominator
                                      for j in others if labels[j] == labels[i]]).mean())
    assert supcon_loss(z, labels) == pytest.approx(float(torch.stack(expected).mean()), abs=1e-5)


def test_pk_batches_draw_p_classes_k_each():
    from src.models.train import pk_batches
    groups = ["human"] * 30 + ["qwen"] * 6 + ["llama"] * 6 + ["gemma"] * 6
    out = pk_batches(groups, 8, seed=1)
    assert len(out) == 6                                 # ceil(48 / 8)
    for batch in out:
        counts = pd.Series([groups[i] for i in batch]).value_counts()
        assert len(batch) == 8 and len(counts) == 2 and set(counts) == {4}


def test_knn_scores_divide_by_class_share():
    from src.models.deberta import knn_scores
    index = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], np.float32)     # 3 humans at (1, 0), 1 AI at (0, 1)
    y = np.array([0, 0, 0, 1])
    q = np.array([[0.6, 0.8]], np.float32)
    # weights: humans 0.6 each, AI 0.8; shares 3/4 and 1/4 -> AI 0.8 / 0.25 = 3.2, human 1.8 / 0.75 = 2.4
    assert knn_scores(q, index, y, k=4)[0] == pytest.approx(3.2 / 5.6, abs=1e-5)
    assert knn_scores(q, index, y, k=1)[0] == pytest.approx(1.0)


@pytest.mark.parametrize("supcon", ["binary", "source"])
def test_m3_supcon_and_knn_replay(deberta_dir, supcon):
    from src.models.deberta import KnnView
    train_rows = TRAIN.assign(family=["qwen"] * 12 + ["llama"] * 12 + ["human"] * 24)
    model = M3Text(deberta_dir, epochs=8, batch_size=8, lr=1e-3, supcon=supcon, knn=True).fit(train_rows)
    assert model.name == f"m3_text_deberta_supcon-{supcon}_s0"
    with pytest.raises(RuntimeError):
        model.score(TRAIN["text"])                       # kNN needs K chosen on val first
    model.select(TRAIN)
    assert model.k in (1, 5, 10, 20, 50, 100, 200) and model.k_history == [model.k]
    assert separates(model.score(TRAIN["text"]))
    view = KnnView(model).fit(TRAIN)
    assert view.name == f"m3_text_deberta_supcon-{supcon}_knn_s0"
    assert separates(view.score(TRAIN["text"]))


def test_m1_scores_minus_binoculars(store_dir):
    from src.models.binoculars import M1
    scores = M1(store_dir).fit(TRAIN).score(TRAIN["text"])
    assert scores[0] == pytest.approx(-0.7) and separates(scores)


def test_evaluation_cli_builds_models(store_dir):
    from src.evaluation.cli import build, parser
    args = parser().parse_args(["s1", "--model", "m3_fusion", "--seed", "2", "--supcon", "binary", "--knn",
                                "--store", str(store_dir), "--epochs", "3"])
    model = build(args)
    assert model.name == "m3_fusion_deberta-v3-base_supcon-binary_olmo2_1b_s2"
    assert model.knn and model.epochs == 3 and model.supcon == "binary"
    assert build(parser().parse_args(["s3", "--model", "m1", "--store", str(store_dir)])).name == "m1_binoculars_olmo2_1b"


@pytest.mark.parametrize("bad_stage", ["loss", "gradient"])
def test_train_stops_before_optimizer_update_on_nonfinite(bad_stage):
    from src.models.train import train

    class BadGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            return torch.full_like(grad, float("nan"))

    class Broken(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))

        def forward(self, x):
            w = self.weight * float("nan") if bad_stage == "loss" else BadGradient.apply(self.weight)
            return x[:, None] * w

    net = Broken()
    collate = lambda idx: ({"x": torch.ones(len(idx))}, torch.tensor(idx) % 2)
    with pytest.raises(FloatingPointError, match=f"{bad_stage}.*epoch 1, step 1"):
        train(net, collate, 2, [0, 1], [{"params": list(net.parameters()), "lr": 0.1}], 1, 2)
    assert torch.equal(net.weight.detach().cpu(), torch.ones(2))


def test_predict_rejects_nonfinite_scores_and_embeddings():
    from src.models.train import predict
    net = torch.nn.Linear(2, 2)
    collate = lambda idx: ({"input": torch.ones(len(idx), 2)}, None)
    with torch.no_grad():
        net.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="prediction/embedding"):
        predict(net, collate, 2, 2)
    with pytest.raises(FloatingPointError, match="prediction/embedding"):
        predict(net, collate, 2, 2, output=lambda m, inputs: m(**inputs))


@pytest.mark.parametrize("bad_part", ["index", "queries"])
def test_knn_rejects_nan_instead_of_returning_neutral_score(bad_part):
    from src.models.deberta import knn_scores
    queries, index = np.ones((1, 2), np.float32), np.eye(2, dtype=np.float32)
    (index if bad_part == "index" else queries)[0, 0] = np.nan
    with pytest.raises(FloatingPointError, match=f"kNN {bad_part}"):
        knn_scores(queries, index, np.array([0, 1]), k=1)
    # A valid query with no positive similarity still gets the intended fallback.
    assert knn_scores(-np.ones((1, 2), np.float32), np.eye(2, dtype=np.float32), [0, 1], 2)[0] == 0.5


def test_fp32_m3_cli_names_and_precision_propagation(deberta_dir, monkeypatch):
    import src.models.deberta as deberta
    from src.evaluation.cli import build, parser
    model = build(parser().parse_args(["s1", "--model", "m3_text", "--backbone", deberta_dir,
                                      "--m3-precision", "fp32", "--knn", "--epochs", "1"]))
    assert model.name == "m3_text_deberta_fp32_s0"
    calls = []
    real_train, real_predict = deberta.train, deberta.predict

    def training(*args, **kwargs):
        calls.append(("train", kwargs["precision"]))
        return real_train(*args, **kwargs)

    def prediction(*args, **kwargs):
        calls.append(("predict", kwargs["precision"]))
        return real_predict(*args, **kwargs)

    monkeypatch.setattr(deberta, "train", training)
    monkeypatch.setattr(deberta, "predict", prediction)
    model.fit(TRAIN)
    model.select(TRAIN)
    assert np.isfinite(model.score(TRAIN.text)).all()
    assert calls[0] == ("train", "fp32") and all(p == "fp32" for _, p in calls)
    assert sum(kind == "predict" for kind, _ in calls) == 4


def test_m3_loads_fp16_checkpoint_with_fp32_training_weights(tmp_path):
    import json
    from transformers import DebertaV2Config, DebertaV2Model
    from src.models.deberta import M3Net
    config = DebertaV2Config(vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                            intermediate_size=32, max_position_embeddings=32)
    DebertaV2Model(config).half().save_pretrained(tmp_path)
    # Like Microsoft's checkpoint: weights are FP16, config does not specify dtype.
    config_path = tmp_path / "config.json"
    saved = json.loads(config_path.read_text())
    saved.pop("dtype", None)
    saved.pop("torch_dtype", None)
    config_path.write_text(json.dumps(saved))
    net = M3Net(str(tmp_path))
    assert {p.dtype for p in net.parameters()} == {torch.float32}
    # Zero gradients must not produce 0/0 in AdamW's epsilon term.
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-5)
    for p in net.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    assert all(torch.isfinite(p).all().item() for p in net.parameters())


@pytest.mark.parametrize("dev,precision", [("cpu", "fp32"), ("cuda", "fp32"), ("cuda", "bf16")])
def test_m3_relative_attention_with_padding(dev, precision, monkeypatch):
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    from transformers import AutoModel, DebertaV2Config, DebertaV2Model
    from src.models.deberta import M3Net
    from src.models.train import _autocast
    config = DebertaV2Config(vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                            intermediate_size=64, max_position_embeddings=64, relative_attention=True,
                            pos_att_type=["p2c", "c2p"], share_att_key=True, position_biased_input=False,
                            position_buckets=16, norm_rel_ebd="layer_norm")
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda _, **kwargs: DebertaV2Model(config).to(kwargs["dtype"]))
    net = M3Net("tiny").to(dev).train()
    ids = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 0, 0]], device=dev)
    with _autocast(dev, precision):
        logits = net(input_ids=ids, attention_mask=ids.ne(0).long())
    loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([0, 1], device=dev))
    loss.backward()
    assert torch.isfinite(loss).item()
    assert all(torch.isfinite(p.grad).all().item() for p in net.parameters() if p.grad is not None)


@pytest.mark.parametrize("kind", ["m0", "m0_style", "m0_tfidf_style", "m1", "m2", "m3_text", "m3_fusion"])
def test_checkpoint_replays_frozen_s1_metrics(kind, deberta_dir, store_dir, tmp_path):
    from functools import partial
    from src.models.checkpoint import save
    from src.evaluation.cli import build, parser
    from src.evaluation.drift import run_s1
    from src.evaluation.reproduce import context, verify
    ordered = [t for pair in zip(AI, HUMAN) for t in pair]
    records = []
    for i, text in enumerate(ordered):
        part = "train" if i < 32 else "val" if i < 40 else "test_A"
        record = dict(scenario="S1", fold=None, part=part, table="sample", id=str(i),
                      label="ai" if i % 2 == 0 else "human", family="ai" if i % 2 == 0 else "human")
        records.append(record)
        if part == "test_A":
            records.append({**record, "part": "test_B"})
    assignments = pd.DataFrame(records)
    assignment_path = tmp_path / "assignments.parquet"
    assignments.to_parquet(assignment_path)
    args = parser().parse_args(["s1", "--model", kind, "--store", str(store_dir), "--backbone", deberta_dir,
                               "--epochs", "1", "--batch-size", "8", "--knn", "--m3-precision", "fp32",
                               "--assignments", str(assignment_path)])
    model = build(args)
    model.run_context = context(args, model)
    model.checkpoint_dir = tmp_path / "checkpoints"
    if not hasattr(model, "save"):
        model.save = partial(save, model, kind=kind, pair=args.pair)
    metrics, scores = run_s1(model, assignments, {("sample", str(i)): t for i, t in enumerate(ordered)}, typo_rate=None)
    directory = model.checkpoint_dir / "S1" / model.name
    result = verify(directory, str(store_dir) if kind in ("m1", "m2", "m3_fusion") else None)
    actual = next(r for r in result if r["part"] == "test_B" and r["family"] == "all" and r["method"] == "softmax")
    expected = next(r for r in metrics["results"] if r["part"] == "test_B" and r["family"] == "all")
    assert actual["tpr"] == expected["tpr"] and actual["auroc"] == expected["auroc"]
    with (directory / "evaluation.parquet").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="Artifact changed"):
        verify(directory, str(store_dir))


@pytest.mark.parametrize("kind", ["m3_text", "m3_fusion"])
def test_rescore_rebuilds_inference_artifacts_and_replays(kind, deberta_dir, store_dir, tmp_path):
    import json
    from functools import partial
    from src.models.checkpoint import load, save
    from src.evaluation.cli import build, parser
    from src.evaluation.drift import run_s1
    from src.evaluation.reproduce import context, verify
    from src.evaluation.rescore import rescore
    ordered = [t for pair in zip(AI, HUMAN) for t in pair]
    records = []
    for i, text in enumerate(ordered):
        part = "train" if i < 32 else "val" if i < 40 else "test_A"
        record = dict(scenario="S1", fold=None, part=part, table="sample", id=str(i),
                      label="ai" if i % 2 == 0 else "human", family="ai" if i % 2 == 0 else "human")
        records.append(record)
        if part == "test_A":
            records.append({**record, "part": "test_B"})
    assignments = pd.DataFrame(records)
    assignments.to_parquet(tmp_path / "assignments.parquet")
    args = parser().parse_args(["s1", "--model", kind, "--store", str(store_dir), "--backbone", deberta_dir,
                                "--epochs", "1", "--batch-size", "8", "--knn",
                                "--assignments", str(tmp_path / "assignments.parquet")])
    model = build(args)
    model.inference_precision = "bf16"   # an old checkpoint (CPU ignores BF16, so scores stay comparable)
    model.run_context = context(args, model)
    model.checkpoint_dir = tmp_path / "checkpoints"
    run_s1(model, assignments, {("sample", str(i)): t for i, t in enumerate(ordered)}, typo_rate=None)
    source = model.checkpoint_dir / "S1" / model.name
    store = str(store_dir) if kind == "m3_fusion" else None
    report = rescore(source, tmp_path / "rescored", store)
    out = tmp_path / "rescored"
    assert report["before"]["inference_precision"] == "bf16" and report["k"] is not None
    assert json.loads((out / "metadata.json").read_text())["inference_precision"] == "fp32"
    assert load(out, store_dir=store).inference_precision == "fp32"
    assert (out / "source_train.zip").is_file() and (out / "rescore.json").is_file()
    assert report["max_abs_score_change"]["softmax"] < 1e-5   # CPU: same numbers in both precisions
    result = verify(out, store)
    assert {r["method"] for r in result} == {"softmax", "knn"}
    with pytest.raises(ValueError, match="exists"):
        rescore(source, out, store)


def test_cli_run_records_seed_and_refuses_overwrite(tmp_path, monkeypatch):
    import json
    import src.evaluation.cli as cli
    rows = []
    texts = {}
    for part in ("train", "val", "test_A", "test_B"):
        for i in range(12):
            identifier = f"{part}_{i}"
            rows.append(dict(scenario="S1", fold=None, part=part, table="sample", id=identifier,
                             label="ai" if i % 2 else "human", family="ai" if i % 2 else "human"))
            texts[("sample", identifier)] = AI[i] if i % 2 else HUMAN[i]
    assignments = tmp_path / "assignments.parquet"
    pd.DataFrame(rows).to_parquet(assignments)
    monkeypatch.setattr(cli, "load_texts", lambda: texts)
    args = ["s1", "--model", "m0", "--seed", "2", "--run-id", "trial",
            "--assignments", str(assignments), "--checkpoint-dir", str(tmp_path / "ckpt"),
            "--output-dir", str(tmp_path / "results")]
    assert cli.main(args) == 0
    run = json.loads((tmp_path / "results/trial/run.json").read_text())
    assert run["arguments"]["seed"] == 2
    assert "S1_m0_tfidf_logreg_s2.json" in run["result_sha256"]
    assert (tmp_path / "ckpt/trial/S1/m0_tfidf_logreg_s2/sha256.json").exists()
    assert cli.main(args) == 2


@pytest.mark.parametrize("kind", ["m0", "m1", "m3_text", "m3_fusion"])
def test_score_part_uses_frozen_threshold_and_replays_val_first(kind, deberta_dir, store_dir, tmp_path):
    import json
    from functools import partial
    from src.models.checkpoint import load, save
    from src.evaluation.cli import build, parser
    from src.evaluation.drift import run_s1
    from src.evaluation.reproduce import context
    from src.evaluation.score import score_part
    ordered = [t for pair in zip(AI, HUMAN) for t in pair]
    texts = {("sample", str(i)): t for i, t in enumerate(ordered)}
    records = []
    for i in range(len(ordered)):
        part = "train" if i < 32 else "val" if i < 40 else "test_A"
        record = dict(scenario="S1", fold=None, part=part, table="sample", id=str(i),
                      label="ai" if i % 2 == 0 else "human", family="old_ai" if i % 2 == 0 else "human")
        records.append(record)
        if part == "test_A":
            records.append({**record, "part": "test_B"})
    fit_rows = pd.DataFrame(records)
    fit_rows.to_parquet(tmp_path / "assignments.parquet")
    args = parser().parse_args(["s1", "--model", kind, "--store", str(store_dir), "--backbone", deberta_dir,
                                "--epochs", "1", "--batch-size", "8", "--knn", "--m3-precision", "fp32",
                                "--assignments", str(tmp_path / "assignments.parquet")])
    model = build(args)
    model.run_context = context(args, model)
    model.checkpoint_dir = tmp_path / "checkpoints"
    if not hasattr(model, "save"):
        model.save = partial(save, model, kind=kind, pair=args.pair)
    run_s1(model, fit_rows, texts, typo_rate=None)
    directory = model.checkpoint_dir / "S1" / model.name
    store = str(store_dir) if kind in ("m1", "m3_fusion") else None
    # A new part added after training: the same essays as Test A, under another name.
    later = pd.concat([fit_rows, fit_rows[fit_rows["part"] == "test_A"].assign(part="test_C")], ignore_index=True)
    scored, report = score_part(directory, "test_C", store=store, atol=1e-5, assignments=later, texts=texts)
    reference = load(directory, store_dir=store)
    test_c = later[later["part"] == "test_C"]
    assert len(scored) == len(test_c) and "text" not in scored and set(scored["part"]) == {"test_C"}
    np.testing.assert_allclose(scored["score"], reference.score([texts[("sample", i)] for i in test_c["id"]]), atol=1e-5)
    calibration = json.loads((directory / "calibration.json").read_text())
    assert report["calibration"] == calibration and report["replay_max_abs_change"]["softmax"] <= 1e-5
    methods = {r["method"] for r in report["results"]}
    assert methods == ({"softmax", "knn"} if kind.startswith("m3") else {"softmax"})
    assert ("knn_score" in scored) == kind.startswith("m3")
    overall = next(r for r in report["results"] if r["method"] == "softmax" and r["family"] == "all")
    assert overall["tpr"] == float((scored.loc[scored["y"] == 1, "score"] > calibration["softmax"]).mean())
    assert {r["family"] for r in report["results"]} == {"all", "old_ai"}
    with pytest.raises(ValueError, match="No rows"):
        score_part(directory, "test_D", store=store, atol=1e-5, assignments=later, texts=texts)
    # A stored validation score that no longer replays must stop the scoring.
    stored = pd.read_parquet(directory / "evaluation.parquet")
    stored.loc[stored["part"] == "val", "score"] += 0.5
    stored.to_parquet(directory / "evaluation.parquet", index=False)
    with pytest.raises(ValueError, match="Artifact changed"):
        score_part(directory, "test_C", store=store, atol=1e-5, assignments=later, texts=texts)
    inventory = json.loads((directory / "sha256.json").read_text())
    from src.evaluation.reproduce import sha256
    inventory["evaluation.parquet"] = sha256(directory / "evaluation.parquet")
    (directory / "sha256.json").write_text(json.dumps(inventory))
    with pytest.raises(AssertionError, match="Replay on val failed"):
        score_part(directory, "test_C", store=store, atol=1e-5, assignments=later, texts=texts)
    if kind.startswith("m3"):
        meta = json.loads((directory / "metadata.json").read_text())
        meta["inference_precision"] = "bf16"
        (directory / "metadata.json").write_text(json.dumps(meta))
        inventory["metadata.json"] = sha256(directory / "metadata.json")
        (directory / "sha256.json").write_text(json.dumps(inventory))
        with pytest.raises(ValueError, match="rescore it to FP32"):
            score_part(directory, "test_C", store=store, atol=1e-5, assignments=later, texts=texts)


@pytest.mark.parametrize("kind", ["m3_text", "m3_fusion"])
def test_embed_parts_exports_embeddings_that_reproduce_knn_scores(kind, deberta_dir, store_dir, tmp_path):
    from functools import partial
    from src.models.checkpoint import load, save
    from src.models.deberta import knn_scores
    from src.evaluation.cli import build, parser
    from src.evaluation.drift import run_s1
    from src.evaluation.embed import embed_parts
    from src.evaluation.reproduce import context
    ordered = [t for pair in zip(AI, HUMAN) for t in pair]
    texts = {("sample", str(i)): t for i, t in enumerate(ordered)}
    records = []
    for i in range(len(ordered)):
        part = "train" if i < 32 else "val" if i < 40 else "test_A"
        record = dict(scenario="S1", fold=None, part=part, table="sample", id=str(i),
                      label="ai" if i % 2 == 0 else "human", family="old_ai" if i % 2 == 0 else "human")
        records.append(record)
        if part == "test_A":
            records.append({**record, "part": "test_B"})
    rows = pd.DataFrame(records)
    rows.to_parquet(tmp_path / "assignments.parquet")
    for knn in (True, False):
        args = parser().parse_args(["s1", "--model", kind, "--store", str(store_dir), "--backbone", deberta_dir,
                                    "--epochs", "1", "--batch-size", "8", "--m3-precision", "fp32",
                                    "--assignments", str(tmp_path / "assignments.parquet"), *(["--knn"] if knn else []),
                                    "--seed", "0" if knn else "1"])
        model = build(args)
        model.run_context = context(args, model)
        model.checkpoint_dir = tmp_path / f"checkpoints_{knn}"
        model.save = partial(save, model, kind=kind, pair=args.pair) if not hasattr(model, "save") else model.save
        run_s1(model, rows, texts, typo_rate=None)
        directory = model.checkpoint_dir / "S1" / model.name
        store = str(store_dir) if kind == "m3_fusion" else None
        if not knn:
            with pytest.raises(ValueError, match="no kNN index"):
                embed_parts(directory, store=store, assignments=rows, texts=texts)
            continue
        arrays, report = embed_parts(directory, store=store, atol=1e-5, assignments=rows, texts=texts)
        assert report["parts"] == {"val": 8, "test_A": 8, "test_B": 8} and report["replay_max_abs_change_knn"] <= 1e-5
        np.savez(tmp_path / "e.npz", **arrays)
        saved = np.load(tmp_path / "e.npz")
        reference = load(directory, store_dir=store)
        test_b = rows[rows["part"] == "test_B"]
        assert saved["test_B/id"].tolist() == test_b["id"].tolist() and saved["test_B/y"].tolist() == [1, 0] * 4
        assert saved["index"].shape == (32, saved["test_B/z"].shape[1]) and int(saved["k"]) == reference.k
        np.testing.assert_allclose(knn_scores(saved["test_B/z"], saved["index"], saved["index_y"], int(saved["k"])),
                                   reference.score_knn([texts[("sample", i)] for i in test_b["id"]]), atol=1e-5)
