"""Training loop of the torch detectors (M2, M3, M4): class-weighted CE, AdamW with linear warm-up and decay, bf16
autocast on GPU, gradient clipping, fixed epochs (no early stopping: val belongs to the scenario runner).
Optional SupCon on z, with P x K batches so every batch has positives."""

import math
import random
import time
from pathlib import Path

import numpy as np
import torch


def short_name(backbone):
    """'microsoft/deberta-v3-base' or '.../microsoft__deberta-v3-base' -> 'deberta-v3-base'"""
    return Path(backbone).name.split("__")[-1]


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(y):
    counts = np.bincount(np.asarray(y), minlength=2)
    return torch.tensor(len(y) / (2 * np.maximum(counts, 1)), dtype=torch.float)


def batches(n, batch_size, shuffle, seed=0, lengths=None):
    """Index lists: shuffled for training; sorted by length for inference (less padding)."""
    order = np.random.default_rng(seed).permutation(n) if shuffle else (
        np.argsort(lengths, kind="stable") if lengths is not None else np.arange(n))
    return [order[i:i + batch_size].tolist() for i in range(0, n, batch_size)]


def pk_batches(groups, batch_size, seed=0):
    """P x K batches: P random classes of `groups`, K essays from each (cycling through each class); as many batches
    as a plain epoch."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    classes = np.unique(groups)
    p = min(len(classes), max(2, batch_size // 4))
    k = batch_size // p
    pools = {c: rng.permutation(np.flatnonzero(groups == c)).tolist() for c in classes}
    cursor = dict.fromkeys(classes, 0)
    out = []
    for _ in range(math.ceil(len(groups) / batch_size)):
        batch = []
        for c in rng.choice(classes, p, replace=False):
            pool = pools[c]
            for _ in range(k):
                if cursor[c] == len(pool):
                    rng.shuffle(pool)
                    cursor[c] = 0
                batch.append(pool[cursor[c]])
                cursor[c] += 1
        out.append(batch)
    return out


def supcon_loss(z, labels, temperature=0.07):
    """SupCon ("out" form) on L2-normalized z [B, D]; anchors without a positive are skipped."""
    sim = z @ z.T / temperature
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    positive = (labels[:, None] == labels[None, :]) & ~self_mask
    n_pos = positive.sum(1)
    keep = n_pos > 0
    if not keep.any():
        return z.sum() * 0
    mean_log_prob = log_prob.masked_fill(~positive, 0).sum(1)[keep] / n_pos[keep]
    return -mean_log_prob.mean()


def _autocast(dev, precision="bf16"):
    return torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda" and precision == "bf16")


def train(module, collate, n, y, groups, epochs, batch_size, seed=0, warmup=0.1, clip=1.0, log_every=100,
          supcon_labels=None, supcon_weight=0.1, temperature=0.07, precision="bf16"):
    """`collate(indices)` -> (inputs, labels); `module(**inputs)` -> logits, or (logits, z) with `supcon_labels`.
    `groups`: AdamW parameter groups, each with its own lr."""
    dev = device()
    module.to(dev).train()
    epoch_batches = (lambda e: pk_batches(supcon_labels, batch_size, seed + e)) if supcon_labels is not None else (
        lambda e: batches(n, batch_size, shuffle=True, seed=seed + e))
    steps = epochs * math.ceil(n / batch_size)
    warm = max(1, int(warmup * steps))
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    drawn = np.concatenate(epoch_batches(0))
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(np.asarray(y)[drawn]).to(dev))
    sc_labels = torch.as_tensor(np.unique(supcon_labels, return_inverse=True)[1]) if supcon_labels is not None else None
    params = [p for g in groups for p in g["params"]]
    step, start = 0, time.time()
    print(f"  train: {n:,} essays, {epochs} epochs, {steps:,} steps, batch {batch_size}, {dev}, "
          f"{precision if dev == 'cuda' else 'fp32'}", flush=True)
    print(f"  trainable parameter dtypes: {sorted({str(p.dtype) for p in params if p.requires_grad})}", flush=True)
    for epoch in range(epochs):
        for indices in epoch_batches(epoch):
            inputs, labels = collate(indices)
            with _autocast(dev, precision):
                out = module(**{k: v.to(dev) for k, v in inputs.items()})
            logits, z = out if isinstance(out, tuple) else (out, None)
            loss = loss_fn(logits.float(), labels.to(dev))
            if sc_labels is not None:
                loss = loss + supcon_weight * supcon_loss(z.float(), sc_labels[indices].to(dev), temperature)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"{type(module).__name__}: non-finite loss at epoch {epoch + 1}, "
                                         f"step {step + 1}; row indices {indices}")
            loss.backward()
            try:
                torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
            except RuntimeError as exc:
                bad = [name for name, p in module.named_parameters()
                       if p.grad is not None and not torch.isfinite(p.grad).all().item()]
                raise FloatingPointError(f"{type(module).__name__}: gradient clipping failed at epoch {epoch + 1}, "
                                         f"step {step + 1}; row indices {indices}; "
                                         f"non-finite gradients: {bad[:8]}") from exc
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % log_every == 0 or step == steps:
                elapsed = time.time() - start
                print(f"  epoch {epoch + 1}/{epochs} step {step}/{steps} loss {loss.item():.4f} | "
                      f"{elapsed / 60:.1f} min, ETA {elapsed / step * (steps - step) / 60:.1f} min", flush=True)
    return module


@torch.inference_mode()
def predict(module, collate, n, batch_size, lengths=None, output=None, precision="bf16"):
    """Rows in the original order: P(AI) by default, else `output(module, inputs)` (e.g. embeddings)."""
    dev = device()
    module.to(dev).eval()
    output = output or (lambda m, inputs: torch.softmax(m(**inputs).float(), -1)[:, 1])
    out = None
    for indices in batches(n, batch_size, shuffle=False, lengths=lengths):
        inputs, _ = collate(indices)
        with _autocast(dev, precision):
            values = output(module, {k: v.to(dev) for k, v in inputs.items()}).float().cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"{type(module).__name__}: non-finite prediction/embedding; row indices {indices}")
        if out is None:
            out = np.zeros((n, *values.shape[1:]), dtype=np.float32)
        out[indices] = values
    return out
