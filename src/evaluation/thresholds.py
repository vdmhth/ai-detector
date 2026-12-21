"""Threshold checks on saved scores: TPR / FPR at the val-1%, val-5% and oracle (test-1%, reference only)
thresholds, and test FPR per human subgroup with a Wilson interval."""

import numpy as np

from .metrics import threshold_at_fpr


def _rate(scores, tau):
    return float((np.asarray(scores, dtype=float) > tau).mean())


def threshold_checks(val_human, test_human, test_ai, tau, target=0.01, loose=0.05):
    """Also returns the threshold recomputed from `val_human`, to check that `tau` follows the same rule."""
    tau_loose, tau_oracle = threshold_at_fpr(val_human, loose), threshold_at_fpr(test_human, target)
    return {"tau_check": threshold_at_fpr(val_human, target),
            "tpr": _rate(test_ai, tau), "fpr": _rate(test_human, tau),
            "tpr_val5": _rate(test_ai, tau_loose), "fpr_val5": _rate(test_human, tau_loose),
            "tpr_oracle": _rate(test_ai, tau_oracle), "fpr_oracle": _rate(test_human, tau_oracle)}


def wilson(flagged, n, z=1.96):
    """95% Wilson interval; `flagged` may be fractional (mean over seeds)."""
    if n == 0:
        return np.nan, np.nan
    p = flagged / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - half) / (1 + z * z / n)), float((centre + half) / (1 + z * z / n))


def subgroup_fpr(humans, by):
    """humans: rows with id, seed, flag and `by` -> per group: essays, FPR (mean over seeds), Wilson interval."""
    per_essay = humans.groupby(["id", by], as_index=False)["flag"].mean()
    rows = []
    for group, g in per_essay.groupby(by):
        lo, hi = wilson(g["flag"].sum(), len(g))
        rows.append({by: group, "n": len(g), "fpr": float(g["flag"].mean()), "lo": lo, "hi": hi})
    return rows
