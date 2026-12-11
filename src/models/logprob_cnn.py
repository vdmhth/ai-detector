"""M2: log-prob-only detector (SeqXGPT-lite) on the 6 per-token features and the Binoculars score.

tokens -> 1D-CNN (kernels 3/5/7) -> Transformer encoder -> mean + max pooling = h_lp; [h_lp, Binoculars] -> MLP.
`LogProbEncoder` (up to h_lp) is also M3's log-prob branch. Features are standardized with train statistics."""

import numpy as np
import torch
from torch import nn

from .logprob import Store
from .train import predict, seed_everything, train


class LogProbEncoder(nn.Module):
    def __init__(self, n_features=6, channels=128, layers=2, heads=4, dim_out=128, dropout=0.1):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(n_features, channels, k, padding=k // 2) for k in (3, 5, 7))
        self.project = nn.Linear(3 * channels, channels)
        layer = nn.TransformerEncoderLayer(channels, heads, 4 * channels, dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(2 * channels, dim_out)
        self.dim_out = dim_out

    def forward(self, tokens, mask):
        """tokens [B, T, F], mask [B, T] (1 = real token) -> [B, dim_out]"""
        x = torch.cat([torch.relu(conv(tokens.transpose(1, 2))) for conv in self.convs], 1).transpose(1, 2)
        x = self.transformer(self.project(x), src_key_padding_mask=mask == 0)
        m = mask.unsqueeze(-1).to(x.dtype)
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
        peak = x.masked_fill(m == 0, torch.finfo(x.dtype).min).max(1).values
        return self.out(torch.cat([mean, peak], -1))


class M2Net(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Linear(encoder.dim_out + 1, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 2))

    def forward(self, tokens, mask, doc):
        return self.head(torch.cat([self.encoder(tokens, mask), doc], -1))


class LogProbInputs:
    """Standardized log-prob inputs of a list of texts, padded per batch."""

    def __init__(self, store, max_tokens=1024):
        self.store, self.max_tokens = store, max_tokens

    def fit_stats(self, texts):
        tokens, doc = self.store.get(texts)
        flat = np.concatenate(tokens)
        self.mean, self.std = flat.mean(0), flat.std(0) + 1e-6
        self.doc_mean, self.doc_std = float(doc.mean()), float(doc.std() + 1e-6)

    def load(self, texts):
        tokens, doc = self.store.get(texts)
        tokens = [((t - self.mean) / self.std)[:self.max_tokens] for t in tokens]
        return tokens, (doc - self.doc_mean) / self.doc_std

    @staticmethod
    def pad(tokens, doc, indices):
        """-> dict(tokens [B, T, 6], mask [B, T], doc [B, 1])"""
        rows = [tokens[i] for i in indices]
        length = max(1, max(len(r) for r in rows))
        x = torch.zeros(len(rows), length, rows[0].shape[1])
        mask = torch.zeros(len(rows), length, dtype=torch.long)
        for j, r in enumerate(rows):
            x[j, :len(r)] = torch.from_numpy(r)
            mask[j, :len(r)] = 1
        return {"tokens": x, "mask": mask, "doc": torch.tensor(doc[indices], dtype=torch.float).unsqueeze(-1)}


class M2:
    def __init__(self, store_dir, pair="falcon3_1b", epochs=5, batch_size=64, lr=1e-3, max_tokens=1024, seed=0):
        self.name = f"m2_logprob_cnn_{pair}_s{seed}"
        self.inputs = LogProbInputs(Store(store_dir), max_tokens)
        self.epochs, self.batch_size, self.lr, self.seed = epochs, batch_size, lr, seed

    def fit(self, train_rows):
        seed_everything(self.seed)
        texts, y = list(train_rows["text"]), train_rows["y"].to_numpy()
        self.inputs.fit_stats(texts)
        tokens, doc = self.inputs.load(texts)
        labels = torch.tensor(y)
        self.net = M2Net(LogProbEncoder())
        collate = lambda idx: (LogProbInputs.pad(tokens, doc, idx), labels[idx])
        train(self.net, collate, len(texts), y, [{"params": list(self.net.parameters()), "lr": self.lr}],
              self.epochs, self.batch_size, self.seed)
        return self

    def score(self, texts):
        tokens, doc = self.inputs.load(list(texts))
        collate = lambda idx: (LogProbInputs.pad(tokens, doc, idx), None)
        return predict(self.net, collate, len(tokens), 4 * self.batch_size, lengths=[len(t) for t in tokens])
