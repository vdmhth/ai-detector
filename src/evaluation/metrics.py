"""Metrics: AUROC and TPR@val-1% with the FPR the threshold actually gives on test."""

import numpy as np
from sklearn.metrics import roc_auc_score


def threshold_at_fpr(human_scores, fpr=0.01):
    """Threshold such that at most `fpr` of the val humans score above it."""
    return float(np.quantile(np.asarray(human_scores, dtype=float), 1 - fpr, method="higher"))


def _resampled_means(hits, groups, n_boot, rng):
    if groups is None:
        return hits[rng.integers(0, len(hits), (n_boot, len(hits)))].mean(axis=1)
    return np.mean([_resampled_means(hits[groups == g], None, n_boot, rng) for g in np.unique(groups)], axis=0)


def tpr_ci(ai_scores, tau, groups=None, n_boot=2000, seed=0, alpha=0.05):
    """TPR at a fixed threshold with a bootstrap CI over AI essays; with `groups`, the mean of per-group TPRs."""
    hits = (np.asarray(ai_scores, dtype=float) > tau).astype(float)
    groups = None if groups is None else np.asarray(groups)
    point = hits.mean() if groups is None else np.mean([hits[groups == g].mean() for g in np.unique(groups)])
    boots = _resampled_means(hits, groups, n_boot, np.random.default_rng(seed))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"n_ai": int(len(hits)), "tpr": float(point), "lo": float(lo), "hi": float(hi), "boots": boots}


def difference_ci(a, b, alpha=0.05):
    """a - b for two tpr_ci results on different essays (resampled independently, so use different seeds)."""
    lo, hi = np.quantile(a["boots"] - b["boots"], [alpha / 2, 1 - alpha / 2])
    return {"diff": a["tpr"] - b["tpr"], "lo": float(lo), "hi": float(hi)}


def verdict(diff, threshold):
    """Outcome for a difference predicted to be positive and at least `threshold`."""
    if diff["lo"] > 0:
        return "supported" if diff["diff"] >= threshold else "partially supported"
    return "contradicted" if diff["hi"] < 0 else "not supported"


def evaluate(y, scores, tau):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    ai, human = scores[y == 1], scores[y == 0]
    return {"n_ai": int(len(ai)), "n_human": int(len(human)),
            "auroc": float(roc_auc_score(y, scores)) if len(ai) and len(human) else None,
            "tpr": float((ai > tau).mean()) if len(ai) else None,
            "fpr": float((human > tau).mean()) if len(human) else None}
