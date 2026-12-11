"""S1: fit on DAIGT train, threshold on the val humans, score Test A, Test B and their typo copies."""

import time

import pandas as pd

from ..preprocessing.typos import TYPO_RATE, with_typos
from ..splits.load import load_split
from .metrics import evaluate, threshold_at_fpr

PARTS = ("val", "test_A", "test_B")
TYPO_PARTS = ("test_A", "test_B")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run_s1(model, assignments, texts, fpr=0.01, typo_rate=TYPO_RATE):
    train = load_split(assignments, texts, "S1", "train")
    log(f"S1 {model.name}: fit on {len(train):,} essays")
    model.fit(train)
    parts = [(part, load_split(assignments, texts, "S1", part)) for part in PARTS]
    if hasattr(model, "select"):   # kNN: choose K
        log("choosing K on val")
        model.select(dict(parts)["val"])
    if getattr(model, "checkpoint_dir", None) is not None:
        checkpoint = model.checkpoint_dir / "S1" / model.name
        model.save(checkpoint)
        from .reproduce import prepare
        prepare(model, checkpoint, train)
        log(f"checkpoint saved: {checkpoint}")
    if typo_rate:
        parts += [(f"{part}_typos", with_typos(load_split(assignments, texts, "S1", part), typo_rate))
                  for part in TYPO_PARTS]
    scored = []
    for name, rows in parts:
        log(f"score {name}: {len(rows):,} essays")
        rows["part"] = name
        rows["score"] = model.score(rows["text"])
        scored.append(rows.drop(columns="text"))
    scores = pd.concat(scored, ignore_index=True)
    val_humans = scores[(scores["part"] == "val") & (scores["y"] == 0)]["score"]
    tau = threshold_at_fpr(val_humans, fpr)
    results = []
    for name, _ in parts:
        rows = scores[scores["part"] == name]
        results.append({"part": name, "family": "all", **evaluate(rows["y"], rows["score"], tau)})
        if name.startswith("test_B"):
            humans = rows[rows["y"] == 0]
            for family in sorted(rows.loc[rows["y"] == 1, "family"].unique()):
                subset = pd.concat([humans, rows[rows["family"] == family]])
                results.append({"part": name, "family": family, **evaluate(subset["y"], subset["score"], tau)})
    if getattr(model, "checkpoint_dir", None) is not None:
        from .reproduce import finish
        finish(model, checkpoint, parts, tau, fpr)
    log("S1 done")
    return {"model": model.name, "scenario": "S1", "target_fpr": fpr, "tau": tau, "typo_rate": typo_rate,
            "results": results}, scores
