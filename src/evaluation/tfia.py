"""TFIA: add n support essays (labelled AI) to the kNN index of a trained M3 model and score the new family again.

Per family, draw, condition (`new` = support of the family, `seen` = control) and n: K stays, the threshold is set
again on the val humans, support essays are left out of the test. Same scores as `models.deberta.knn_scores`; the
stored index is searched once (top K per query), then merged with the support."""

import numpy as np
import pandas as pd

from .metrics import evaluate, threshold_at_fpr

NS = (0, 10, 25, 50, 100)


def _part(arrays, part):
    frame = pd.DataFrame({c: arrays[f"{part}/{c}"] for c in ("table", "id", "family", "y")})
    return frame.assign(row=np.arange(len(frame))), np.asarray(arrays[f"{part}/z"], np.float32)


def top_k(queries, index, index_y, k, chunk=4096):
    """Similarities and labels of each query's k nearest index rows."""
    sims, labels = [], []
    for start in range(0, len(queries), chunk):
        s = queries[start:start + chunk] @ index.T
        idx = np.argpartition(-s, min(k, s.shape[1]) - 1, axis=1)[:, :k]
        sims.append(np.take_along_axis(s, idx, 1))
        labels.append(index_y[idx])
    return np.concatenate(sims), np.concatenate(labels).astype(np.float32)


def nearest_neighbour(arrays, part="test"):
    """Per family of `part`: share of essays whose nearest index row is AI (the 1-NN TPR, or FPR for humans)."""
    frame, z = _part(arrays, part)
    _, labels = top_k(z, np.asarray(arrays["index"], np.float32), np.asarray(arrays["index_y"]), 1)
    return (frame.assign(nn_ai=labels[:, 0]).groupby("family")["nn_ai"].agg(n="size", nn_ai="mean").reset_index())


def scores(base, queries, support_z, k, prior_ai):
    """kNN AI score of `queries` from their stored top K (`base`) plus the AI rows `support_z`."""
    sims, labels = base
    if len(support_z):
        sims = np.concatenate([sims, queries @ support_z.T], axis=1)
        labels = np.concatenate([labels, np.ones((len(queries), len(support_z)), np.float32)], axis=1)
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        sims, labels = np.take_along_axis(sims, idx, 1), np.take_along_axis(labels, idx, 1)
    prior = np.clip([1 - prior_ai, prior_ai], 1e-6, None)
    w = np.clip(sims, 0, None)
    ai, human = (w * labels).sum(1) / prior[1], (w * (1 - labels)).sum(1) / prior[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ai + human > 0, ai / (ai + human), 0.5).astype(np.float32)


def tfia_checkpoint(arrays, support, ns=NS, fpr=0.01, ref="test_A", test="test_B"):
    """-> one row per (family, draw, condition, n). `ref` / `test`: test_A / test_B in S1, val / test in S3."""
    index, index_y, k = np.asarray(arrays["index"], np.float32), np.asarray(arrays["index_y"]), int(arrays["k"])
    val, z_val = _part(arrays, "val")
    test_a, z_a = _part(arrays, ref)
    test_b, z_b = _part(arrays, test)
    humans = z_val[val["y"].to_numpy() == 0]
    base = {name: top_k(z, index, index_y, k) for name, z in (("val", humans), ("A", z_a), ("B", z_b))}
    row_a, row_b = test_a.set_index("id")["row"], test_b.set_index("id")["row"]
    out = []
    for draw, chosen in support.groupby("draw"):
        seen = chosen[chosen["set"] == "support_seen"].sort_values("rank")
        z_seen = z_a[row_a.loc[seen["id"]].to_numpy()]
        keep_a = ~test_a["id"].isin(seen["id"]).to_numpy()
        for family, new in chosen[chosen["set"] == "support"].groupby("family"):
            new = new.sort_values("rank")
            z_new = z_b[row_b.loc[new["id"]].to_numpy()]
            keep_b = ((test_b["y"] == 0) | ((test_b["family"] == family) & ~test_b["id"].isin(new["id"]))).to_numpy()
            for condition, z_support in (("new", z_new), ("seen", z_seen)):
                for n in ns:
                    if n > len(z_support):
                        continue
                    add = z_support[:n]
                    prior_ai = (index_y.sum() + n) / (len(index_y) + n)
                    tau = threshold_at_fpr(scores(base["val"], humans, add, k, prior_ai), fpr)
                    s_b = scores(base["B"], z_b, add, k, prior_ai)
                    s_a = scores(base["A"], z_a, add, k, prior_ai)
                    on_b = evaluate(test_b["y"].to_numpy()[keep_b], s_b[keep_b], tau)
                    on_a = evaluate(test_a["y"].to_numpy()[keep_a], s_a[keep_a], tau)
                    out.append({"family": family, "draw": draw, "condition": condition, "n": n, "k": k, "tau": tau,
                                "n_ai": on_b["n_ai"], "tpr": on_b["tpr"], "fpr": on_b["fpr"], "auroc": on_b["auroc"],
                                "tpr_A": on_a["tpr"], "fpr_A": on_a["fpr"]})
    return pd.DataFrame(out)


def tfia_summary(rows):
    """Mean and sd over seeds and draws per (model, family, condition, n), with the share of the gap to Test A
    recovered since n = 0."""
    keys = ["model", "family", "condition", "n"]
    summary = rows.groupby(keys).agg(runs=("tpr", "size"), tpr=("tpr", "mean"), tpr_sd=("tpr", "std"),
                                     fpr=("fpr", "mean"), fpr_max=("fpr", "max"), auroc=("auroc", "mean"),
                                     tpr_A=("tpr_A", "mean")).reset_index()
    zero = summary[summary["n"] == 0].set_index(["model", "family", "condition"])[["tpr", "tpr_A"]]
    start = zero.reindex(pd.MultiIndex.from_frame(summary[["model", "family", "condition"]])).to_numpy()
    gap = start[:, 1] - start[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        summary["gap"] = gap
        summary["gap_recovered"] = np.where(gap > 0, (summary["tpr"].to_numpy() - start[:, 0]) / gap, np.nan)
    return summary
