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
    assert model.name == "m2_logprob_cnn_falcon3_1b_s0"
    assert separates(model.score(TRAIN["text"]))


def test_m3_text_learns_and_names(deberta_dir):
    model = M3Text(deberta_dir, epochs=8, batch_size=8, lr=1e-3).fit(TRAIN)
    assert model.name == "m3_text_deberta_s0"
    scores = model.score(TRAIN["text"])
    assert scores.shape == (48,) and separates(scores)


def test_m3_fusion_trains_m2_first_and_scores(deberta_dir, store_dir):
    model = M3Fusion(deberta_dir, store_dir, epochs=8, batch_size=8, lr=1e-3, m2_epochs=2).fit(TRAIN)
    assert model.name == "m3_fusion_deberta_falcon3_1b_s0"
    assert model.net.lp is model.m2.net.encoder
    assert separates(model.score(TRAIN["text"]))


def test_m4_lora_learns(tokenizer_dir):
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
    assert separates(model.score(TRAIN["text"]))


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
    assert model.name == "m3_fusion_deberta-v3-base_supcon-binary_falcon3_1b_s2"
    assert model.knn and model.epochs == 3 and model.supcon == "binary"
    assert build(parser().parse_args(["s3", "--model", "m1", "--store", str(store_dir)])).name == "m1_binoculars_falcon3_1b"
