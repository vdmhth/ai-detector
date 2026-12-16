"""Fold scenarios (S3 LOFO, S4, S4C, S5): per fold, fit, threshold on its val humans, score val, test and a typo copy.
The mean leaves out fold "all" (S3: the unseen generators, reported per generator)."""

import pandas as pd

from .drift import log

from ..preprocessing.typos import TYPO_RATE, with_typos
from ..splits.load import load_split
from .metrics import evaluate, threshold_at_fpr

PARTS = ("val", "test")


def run_s3(model, assignments, texts, fpr=0.01, typo_rate=TYPO_RATE, folds=None):
    """`folds`: run only these (e.g. one per GPU); fits are seeded, so a fold gives the same model either way."""
    return run_folds(model, assignments, texts, "S3", fpr, typo_rate, folds)


def run_folds(model, assignments, texts, scenario, fpr=0.01, typo_rate=TYPO_RATE, folds=None):
    available = sorted(assignments.loc[assignments["scenario"] == scenario, "fold"].unique())
    if not available or (folds is not None and set(folds) - set(available)):
        raise ValueError(f"Unknown {scenario} folds: {sorted(set(folds or []) - set(available)) or 'none in the assignments'}")
    folds = available if folds is None else [fold for fold in available if fold in folds]
    scored, results, taus = [], [], {}
    for i, fold in enumerate(folds, 1):
        train = load_split(assignments, texts, scenario, "train", fold)
        log(f"{scenario} {model.name}: fold {fold} ({i}/{len(folds)}), fit on {len(train):,} essays")
        model.fit(train)
        parts = [(part, load_split(assignments, texts, scenario, part, fold)) for part in PARTS]
        if hasattr(model, "select"):   # kNN: choose K
            log("choosing K on val")
            model.select(dict(parts)["val"])
        if getattr(model, "checkpoint_dir", None) is not None:
            checkpoint = model.checkpoint_dir / scenario / model.name / str(fold)
            model.save(checkpoint)
            from .reproduce import prepare
            prepare(model, checkpoint, train)
            log(f"checkpoint saved: {checkpoint}")
        if typo_rate:
            parts.append(("test_typos", with_typos(load_split(assignments, texts, scenario, "test", fold), typo_rate)))
        fold_scores = []
        for name, rows in parts:
            log(f"score {name}: {len(rows):,} essays")
            rows["part"] = name
            rows["score"] = model.score(rows["text"])
            fold_scores.append(rows.drop(columns="text"))
        fold_scores = pd.concat(fold_scores, ignore_index=True)
        val_humans = fold_scores[(fold_scores["part"] == "val") & (fold_scores["y"] == 0)]["score"]
        taus[fold] = tau = threshold_at_fpr(val_humans, fpr)
        for name, _ in parts:
            rows = fold_scores[fold_scores["part"] == name]
            results.append({"fold": fold, "part": name, "family": "all", **evaluate(rows["y"], rows["score"], tau)})
            families = sorted(rows.loc[rows["y"] == 1, "family"].unique())
            if name.startswith("test") and len(families) > 1:
                humans = rows[rows["y"] == 0]
                for family in families:
                    subset = pd.concat([humans, rows[rows["family"] == family]])
                    results.append({"fold": fold, "part": name, "family": family,
                                    **evaluate(subset["y"], subset["score"], tau)})
        if getattr(model, "checkpoint_dir", None) is not None:
            from .reproduce import finish
            finish(model, checkpoint, parts, tau, fpr)
        scored.append(fold_scores)
    lofo = [r for r in results if r["fold"] != "all" and r["part"] == "test" and r["family"] == "all"]
    mean = {key: sum(r[key] for r in lofo) / len(lofo) if lofo else None for key in ("auroc", "tpr", "fpr")}
    return ({"model": model.name, "scenario": scenario, "target_fpr": fpr, "typo_rate": typo_rate, "tau": taus,
             "lofo_mean" if scenario == "S3" else "fold_mean": {"n_folds": len(lofo), **mean}, "results": results},
            pd.concat(scored, ignore_index=True))
