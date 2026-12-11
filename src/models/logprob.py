"""Log-prob features from a scorer pair (observer = base, performer = instruct, same tokenizer), cached by text.

Per token: log-prob, entropy and log(1 + rank) under each LM (6 features). Per text: the Binoculars score
(performer log-perplexity / cross-perplexity; lower = more AI-like)."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

FEATURES = ("logp_obs", "entropy_obs", "logrank_obs", "logp_perf", "entropy_perf", "logrank_perf")


def text_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def token_stats(logp, ids):
    """-> [B, T, 3]: log-prob, entropy, log(1 + rank) of `ids` [B, T] under `logp` [B, T, V]."""
    token_logp = logp.gather(-1, ids[..., None])
    entropy = -(logp.exp() * logp).sum(-1)
    rank = (logp > token_logp).sum(-1)
    return torch.stack([token_logp.squeeze(-1), entropy, torch.log1p(rank.float())], -1)


def pair_features(observer_logits, performer_logits, input_ids, attention_mask):
    """-> (token features [B, T-1, 6], Binoculars [B])"""
    obs, perf = (torch.log_softmax(x.float(), -1) for x in (observer_logits, performer_logits))
    ids, mask = input_ids[:, 1:], attention_mask[:, 1:].float()
    tokens = torch.cat([token_stats(obs[:, :-1], ids), token_stats(perf[:, :-1], ids)], -1)
    log_ppl = -(tokens[..., 3] * mask).sum(1) / mask.sum(1)
    full = attention_mask.float()
    x_ppl = (-(obs.exp() * perf).sum(-1) * full).sum(1) / full.sum(1)
    return tokens, log_ppl / x_ppl


class Scorer:
    """Observer / performer pair; calling it scores a batch of texts."""

    def __init__(self, observer, performer, device="cuda", dtype=torch.bfloat16, max_tokens=1024):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(observer)
        probe = "Dear Senator [NAME], I don't think cars (e.g. 1,984 of them) are needed; Venus is hot!"
        if AutoTokenizer.from_pretrained(performer)(probe)["input_ids"] != self.tokenizer(probe)["input_ids"]:
            raise ValueError("observer and performer must share a tokenizer")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.models = [AutoModelForCausalLM.from_pretrained(m, dtype=dtype).to(device).eval()
                       for m in (observer, performer)]
        if len({m.get_output_embeddings().weight.shape[0] for m in self.models}) != 1:
            raise ValueError("observer and performer have different vocabulary sizes")
        self.device, self.max_tokens = device, max_tokens

    @torch.inference_mode()
    def __call__(self, texts):
        """-> (float16 [n_tokens, 6] per text, float32 Binoculars scores)"""
        enc = self.tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True,
                             max_length=self.max_tokens).to(self.device)
        logits = [m(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits for m in self.models]
        tokens, scores = pair_features(*logits, enc["input_ids"], enc["attention_mask"])
        lengths = enc["attention_mask"][:, 1:].sum(1).tolist()
        tokens = tokens.half().cpu().numpy()
        return [t[:n] for t, n in zip(tokens, lengths)], scores.float().cpu().numpy()


def read_store(directory):
    """-> (index by text key: binoculars, start, length; float16 tokens [total, 6])"""
    shards = [np.load(p) for p in sorted(Path(directory).glob("shard-*.npz"))]
    if not shards:
        return pd.DataFrame(columns=["binoculars", "start", "length"]).rename_axis("key"), np.zeros((0, 6), np.float16)
    lengths = np.concatenate([s["lengths"] for s in shards])
    index = pd.DataFrame({"key": np.concatenate([s["keys"] for s in shards]),
                          "binoculars": np.concatenate([s["binoculars"] for s in shards]),
                          "start": np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64),
                          "length": lengths}).set_index("key")
    return index, np.concatenate([s["tokens"] for s in shards])


class Store:
    """Read-only feature store, looked up by cleaned text."""

    def __init__(self, directory):
        self.index, self.tokens = read_store(directory)

    def get(self, texts):
        """-> (float32 [n_tokens, 6] per text, Binoculars scores)"""
        keys = [text_key(t) for t in texts]
        missing = sum(k not in self.index.index for k in keys)
        if missing:
            raise KeyError(f"{missing} of {len(keys)} texts have no log-prob features; rerun the extraction")
        rows = self.index.loc[keys]
        tokens = [self.tokens[s:s + n].astype(np.float32) for s, n in zip(rows["start"], rows["length"])]
        return tokens, rows["binoculars"].to_numpy(np.float32)


def extract(scorer, texts, directory, meta, batch_size=16, shard_size=2000):
    """Score the texts ({key: span}) missing from `directory` and append them as shards; `meta` must match."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta_path = directory / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) != meta:
        raise ValueError(f"{directory} holds features from other settings; use a new directory")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    done = set(read_store(directory)[0].index)
    todo = sorted((k for k in texts if k not in done), key=lambda k: len(texts[k]))
    for start in range(0, len(todo), shard_size):
        keys, tokens, scores = todo[start:start + shard_size], [], []
        for b in range(0, len(keys), batch_size):
            t, s = scorer([texts[k] for k in keys[b:b + batch_size]])
            tokens += t
            scores.append(s)
        path = directory / f"shard-{len(list(directory.glob('shard-*.npz'))):04d}.npz"
        with open(path.with_suffix(".tmp"), "wb") as stream:
            np.savez(stream, keys=np.array(keys), lengths=np.array([len(t) for t in tokens], np.int64),
                     binoculars=np.concatenate(scores), tokens=np.concatenate(tokens))
        os.replace(path.with_suffix(".tmp"), path)
    return len(todo)
