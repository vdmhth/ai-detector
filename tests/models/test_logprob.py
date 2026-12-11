import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models.logprob import FEATURES, extract, pair_features, read_store, text_key
from src.models.span import head_tail


def official_binoculars(observer_logits, performer_logits, input_ids, attention_mask):
    """The official Binoculars metrics.py (perplexity on the performer, entropy observer -> performer)."""
    ce = torch.nn.CrossEntropyLoss(reduction="none")
    labels, mask = input_ids[..., 1:], attention_mask[..., 1:]
    ppl = (ce(performer_logits[..., :-1, :].transpose(1, 2), labels) * mask).sum(1) / mask.sum(1)
    vocab, length = observer_logits.shape[-1], performer_logits.shape[-2]
    x = ce(input=performer_logits.reshape(-1, vocab), target=torch.softmax(observer_logits, -1).reshape(-1, vocab))
    x = x.view(-1, length)
    return ppl / ((x * attention_mask).sum(1) / attention_mask.sum(1))


def test_pair_features_match_brute_force_and_official_binoculars():
    torch.manual_seed(0)
    obs, perf = torch.randn(2, 6, 11), torch.randn(2, 6, 11)
    ids = torch.randint(0, 11, (2, 6))
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
    tokens, scores = pair_features(obs, perf, ids, mask)
    assert tokens.shape == (2, 5, len(FEATURES))
    assert torch.allclose(scores, official_binoculars(obs, perf, ids, mask), atol=1e-5)
    for col, logits in ((0, obs), (3, perf)):
        p = torch.softmax(logits[1, 2], -1)
        target = ids[1, 3]
        assert tokens[1, 2, col] == pytest.approx(float(p[target].log()), abs=1e-5)
        assert tokens[1, 2, col + 1] == pytest.approx(float(-(p * p.log()).sum()), abs=1e-5)
        assert tokens[1, 2, col + 2] == pytest.approx(np.log1p(int((p > p[target]).sum())), abs=1e-5)


class WordTokenizer:
    """Fast-tokenizer stand-in: one token per whitespace-separated word, with character offsets."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        offsets, position = [], 0
        for word in text.split():
            start = text.index(word, position)
            offsets.append((start, start + len(word)))
            position = start + len(word)
        return {"offset_mapping": offsets}


def test_head_tail_keeps_short_text_and_cuts_long_text_at_token_boundaries():
    short = "one two three"
    assert head_tail(short, WordTokenizer(), head=2, tail=2) == short
    long = "a1 a2 a3\n\nm1 m2 m3 z1 z2."
    assert head_tail(long, WordTokenizer(), head=2, tail=2) == "a1 a2 z1 z2."


class FakeScorer:
    def __init__(self):
        self.seen = []

    def __call__(self, texts):
        self.seen += texts
        return [np.full((len(t.split()), 6), i, np.float16) for i, t in enumerate(texts)], \
            np.array([len(t) for t in texts], np.float32)


def test_extract_appends_only_new_texts_and_checks_settings(tmp_path):
    meta = {"observer": "o", "performer": "p"}
    texts = {text_key(t): t for t in ("one two", "three four five", "six")}
    scorer = FakeScorer()
    assert extract(scorer, texts, tmp_path, meta, batch_size=2, shard_size=2) == 3
    texts[text_key("seven eight")] = "seven eight"
    assert extract(scorer, texts, tmp_path, meta) == 1
    assert scorer.seen.count("one two") == 1 and len(list(tmp_path.glob("shard-*.npz"))) == 3
    index, tokens = read_store(tmp_path)
    key = text_key("three four five")
    start, length = index.at[key, "start"], index.at[key, "length"]
    assert index.at[key, "binoculars"] == len("three four five") and length == 3
    assert tokens[start:start + length].shape == (3, 6)
    assert json.loads((tmp_path / "meta.json").read_text()) == meta
    with pytest.raises(ValueError, match="other settings"):
        extract(scorer, texts, tmp_path, {"observer": "x", "performer": "p"})
