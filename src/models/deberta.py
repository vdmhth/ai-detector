"""M3: DeBERTa-v3 detectors.

`M3Text`: head + tail span -> DeBERTa-v3 -> mean pooling. `M3Fusion` adds the M2 log-prob encoder (trained alone
first, then fine-tuned) and the Binoculars score, with modality dropout. Both: MLP -> z (256, L2-normalized) ->
binary head; loss CE, optionally + SupCon on z (`supcon="binary"` or `"source"`).
Scores: softmax of the head; with `knn=True` also kNN on z over the training embeddings (K chosen on val by
`select`), which `KnnView` replays, so one training gives both."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..evaluation.metrics import evaluate, threshold_at_fpr
from .logprob_cnn import M2, LogProbInputs
from .span import head_tail
from .train import device, predict, seed_everything, short_name, train

KS = (1, 5, 10, 20, 50, 100, 200)


class M3Net(nn.Module):
    def __init__(self, backbone, lp_encoder=None, dim=256, modality_dropout=0.2):
        super().__init__()
        from transformers import AutoModel
        self.text = AutoModel.from_pretrained(backbone)
        self.lp = lp_encoder
        width = self.text.config.hidden_size + (lp_encoder.dim_out + 1 if lp_encoder else 0)
        self.fuse = nn.Sequential(nn.Linear(width, dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim, dim))
        self.head = nn.Linear(dim, 2)
        self.modality_dropout = modality_dropout
        self.return_z = False

    def embed(self, input_ids, attention_mask, tokens=None, mask=None, doc=None):
        """-> z [B, 256], L2-normalized"""
        hidden = self.text(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(hidden.dtype)
        parts = [(hidden * m).sum(1) / m.sum(1).clamp(min=1)]
        if self.lp is not None:
            parts.append(torch.cat([self.lp(tokens, mask), doc], -1))
            if self.training and self.modality_dropout:
                r = torch.rand(len(input_ids), 1, device=input_ids.device)
                parts[0] = parts[0] * (r >= self.modality_dropout / 2)
                parts[1] = parts[1] * ((r < self.modality_dropout / 2) | (r >= self.modality_dropout))
        return F.normalize(self.fuse(torch.cat(parts, -1)).float(), dim=-1)

    def forward(self, **inputs):
        z = self.embed(**inputs)
        logits = self.head(z)
        return (logits, z) if self.return_z else logits


def knn_scores(queries, index, index_y, k, chunk=4096):
    """AI score per query: similarity-weighted AI share of its k nearest index rows (cosine), each class divided by
    its share of the index."""
    dev = device()
    index, y = torch.as_tensor(index, device=dev), torch.as_tensor(index_y, device=dev).float()
    prior = torch.stack([1 - y.mean(), y.mean()]).clamp(min=1e-6)
    out = []
    for start in range(0, len(queries), chunk):
        q = torch.as_tensor(queries[start:start + chunk], device=dev)
        sims, idx = (q @ index.T).topk(min(k, len(index)), dim=1)
        w = sims.clamp(min=0)
        ai = (w * y[idx]).sum(1) / prior[1]
        human = (w * (1 - y[idx])).sum(1) / prior[0]
        out.append(torch.where(ai + human > 0, ai / (ai + human), torch.full_like(ai, 0.5)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


class M3Text:
    def __init__(self, backbone, epochs=2, batch_size=16, lr=2e-5, head_lr=1e-3, max_len=512, supcon="none",
                 supcon_weight=0.1, temperature=0.07, knn=False, seed=0):
        if supcon not in ("none", "binary", "source"):
            raise ValueError(f"supcon must be none, binary or source, not {supcon}")
        suffix = "" if supcon == "none" else f"_supcon-{supcon}"
        self.name = f"m3_text_{short_name(backbone)}{suffix}_s{seed}"
        self.backbone, self.epochs, self.batch_size = backbone, epochs, batch_size
        self.lr, self.head_lr, self.max_len, self.seed = lr, head_lr, max_len, seed
        self.supcon, self.supcon_weight, self.temperature, self.knn = supcon, supcon_weight, temperature, knn
        self.knn_calls, self.k_history = [], []

    def encode(self, texts):
        if not hasattr(self, "tokenizer"):
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.backbone)
        spans = [head_tail(t, self.tokenizer) for t in texts]
        return self.tokenizer(spans, truncation=True, max_length=self.max_len)["input_ids"]

    def text_batch(self, ids, indices):
        rows = [ids[i] for i in indices]
        length = max(len(r) for r in rows)
        pad = self.tokenizer.pad_token_id
        input_ids = torch.tensor([r + [pad] * (length - len(r)) for r in rows])
        mask = torch.tensor([[1] * len(r) + [0] * (length - len(r)) for r in rows])
        return {"input_ids": input_ids, "attention_mask": mask}

    def build(self, train_rows):
        return M3Net(self.backbone)

    def groups(self, net):
        return [{"params": list(net.text.parameters()), "lr": self.lr},
                {"params": list(net.fuse.parameters()) + list(net.head.parameters()), "lr": self.head_lr}]

    def batch(self, data, indices):
        return self.text_batch(data["ids"], indices)

    def load(self, texts):
        return {"ids": self.encode(texts)}

    def embeddings(self, data):
        return predict(self.net, lambda idx: (self.batch(data, idx), None), len(data["ids"]), 4 * self.batch_size,
                       lengths=[len(i) for i in data["ids"]], output=lambda m, inputs: m.embed(**inputs))

    def fit(self, train_rows):
        seed_everything(self.seed)
        texts, y = list(train_rows["text"]), train_rows["y"].to_numpy()
        self.net = self.build(train_rows)
        data, labels = self.load(texts), torch.tensor(y)
        sc = None if self.supcon == "none" else (y if self.supcon == "binary" else train_rows["family"].to_numpy())
        self.net.return_z = sc is not None
        train(self.net, lambda idx: (self.batch(data, idx), labels[idx]), len(texts), y, self.groups(self.net),
              self.epochs, self.batch_size, self.seed, supcon_labels=sc, supcon_weight=self.supcon_weight,
              temperature=self.temperature)
        self.net.return_z = False
        if self.knn:
            self.index, self.index_y, self.k = self.embeddings(data), y, None
            self.knn_calls.append({})
        return self

    def select(self, val_rows):
        """Pick K on val: best TPR at the val 1% FPR threshold, then AUROC, then the smaller K."""
        if not self.knn:
            return
        z, y = self.embeddings(self.load(list(val_rows["text"]))), val_rows["y"].to_numpy()
        table = []
        for k in KS:
            s = knn_scores(z, self.index, self.index_y, k)
            table.append({"k": k, **evaluate(y, s, threshold_at_fpr(s[y == 0]))})
        self.k_table = table
        self.k = max(table, key=lambda r: (r["tpr"], r["auroc"], -r["k"]))["k"]
        self.k_history.append(self.k)

    def score(self, texts):
        texts = list(texts)
        data = self.load(texts)
        probs = predict(self.net, lambda idx: (self.batch(data, idx), None), len(data["ids"]), 4 * self.batch_size,
                        lengths=[len(i) for i in data["ids"]])
        if self.knn:
            if self.k is None:
                raise RuntimeError("kNN needs select(val_rows) after fit (the scenario runners call it)")
            self.knn_calls[-1].update(zip(texts, knn_scores(self.embeddings(data), self.index, self.index_y, self.k)))
        return probs


class KnnView:
    """Replays, fit by fit, the kNN scores recorded by an M3 model with `knn=True` (no second training)."""

    def __init__(self, model):
        self.model, self.calls = model, iter(model.knn_calls)
        self.name = model.name.replace(f"_s{model.seed}", f"_knn_s{model.seed}")

    def fit(self, train_rows):
        self.current = next(self.calls)
        return self

    def score(self, texts):
        return np.array([self.current[t] for t in texts], dtype=np.float32)


class M3Fusion(M3Text):
    def __init__(self, backbone, store_dir, pair="falcon3_1b", epochs=2, batch_size=16, lr=2e-5, lp_lr=1e-4,
                 head_lr=1e-3, max_len=512, m2_epochs=5, modality_dropout=0.2, supcon="none", supcon_weight=0.1,
                 temperature=0.07, knn=False, seed=0):
        super().__init__(backbone, epochs, batch_size, lr, head_lr, max_len, supcon, supcon_weight, temperature, knn,
                         seed)
        self.name = self.name.replace("m3_text_", "m3_fusion_").replace(f"_s{seed}", f"_{pair}_s{seed}")
        self.m2 = M2(store_dir, pair, epochs=m2_epochs, seed=seed)
        self.lp_lr, self.modality_dropout = lp_lr, modality_dropout

    def build(self, train_rows):
        self.m2.fit(train_rows)   # log-prob branch: trained alone first (also sets the feature statistics)
        return M3Net(self.backbone, self.m2.net.encoder, modality_dropout=self.modality_dropout)

    def groups(self, net):
        return super().groups(net) + [{"params": list(net.lp.parameters()), "lr": self.lp_lr}]

    def load(self, texts):
        tokens, doc = self.m2.inputs.load(texts)
        return {"ids": self.encode(texts), "tokens": tokens, "doc": doc}

    def batch(self, data, indices):
        return {**self.text_batch(data["ids"], indices), **LogProbInputs.pad(data["tokens"], data["doc"], indices)}
