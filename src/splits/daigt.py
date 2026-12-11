"""DAIGT V2 for S1: cleaned like our data, rows matching a pool A essay removed, AI split by source into
train / val / test; DAIGT humans are train only."""

import random

from ..io import words
from ..preprocessing.clean import clean_text, drop_reasons
from .minhash import match_key, near_duplicates

LABELS = {0: "human", 1: "ai"}


def clean_daigt(frame):
    rows = []
    for i, (text, label, source, prompt) in enumerate(zip(frame["text"], frame["label"], frame["source"],
                                                          frame["prompt_name"])):
        cleaned, flags = clean_text(str(text))
        rows.append({"id": f"daigt-{i:05d}", "group_id": f"daigt-{i:05d}", "label": LABELS[int(label)],
                     "source": source, "essay_prompt_name": prompt, "text": cleaned, "n_words": words(cleaned),
                     "clean_flags": dict(flags), "drop_reasons": drop_reasons(cleaned)})
    return rows


def remove_overlap(rows, pool_a, threshold=0.8):
    """Mark rows that duplicate a pool A essay; returns the overlap log. pool_a: {id: cleaned text}."""
    exact = {}
    for essay_id, text in pool_a.items():
        exact.setdefault(match_key(text), essay_id)
    log = []
    for row in rows:
        match = exact.get(match_key(row["text"]))
        if match:
            row["overlap"] = {"pool_a_id": match, "jaccard": 1.0, "kind": "exact"}
            log.append({"id": row["id"], "label": row["label"], "source": row["source"], **row["overlap"]})
    rest = {row["id"]: row["text"] for row in rows if "overlap" not in row}
    by_id = {row["id"]: row for row in rows}
    for daigt_id, pool_a_id, score in near_duplicates(pool_a, rest, threshold):
        row = by_id[daigt_id]
        if "overlap" not in row or score > row["overlap"]["jaccard"]:
            row["overlap"] = {"pool_a_id": pool_a_id, "jaccard": score, "kind": "near"}
    log += [{"id": r["id"], "label": r["label"], "source": r["source"], **r["overlap"]}
            for r in rows if r.get("overlap", {}).get("kind") == "near"]
    return log


def assign_parts(rows, seed=42, val=0.1, test=0.1):
    """part: None (dropped or overlapping pool A), 'train' (humans; AI train), 'val' / 'test' (AI only)."""
    ai_by_source = {}
    for row in rows:
        row["part"] = None
        if row["drop_reasons"] or "overlap" in row:
            continue
        if row["label"] == "human":
            row["part"] = "train"
        else:
            ai_by_source.setdefault(row["source"], []).append(row)
    for source, group in sorted(ai_by_source.items()):
        group.sort(key=lambda r: r["id"])
        random.Random(f"{seed}:daigt:{source}").shuffle(group)
        n_val, n_test = round(val * len(group)), round(test * len(group))
        for i, row in enumerate(group):
            row["part"] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    return rows
