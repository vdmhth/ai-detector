"""Style statistics of the cleaned texts per group (old vs new data)."""

import re
import statistics

import pandas as pd

from ..io import read_jsonl

SENTENCE = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"[A-Za-z']+")


def features(text):
    words = WORD.findall(text)
    sentences = [s for s in SENTENCE.split(text.strip()) if WORD.search(s)]
    lengths = [len(WORD.findall(s)) for s in sentences] or [0]
    n = max(1, len(words))
    head = [w.lower() for w in words[:200]]
    return {"n_words": len(words), "n_paragraphs": text.count("\n\n") + 1, "sent_len_mean": statistics.mean(lengths),
            "sent_len_sd": statistics.pstdev(lengths), "ttr_200": len(set(head)) / max(1, len(head)),
            "word_len": sum(map(len, words)) / n, "commas_100w": 100 * text.count(",") / n}


def old_vs_new(pools_path="data/processed/pools.jsonl", human_path="data/interim/clean/human.jsonl",
               daigt_path="data/interim/daigt/daigt.jsonl", ai_path="data/interim/clean/ai.jsonl"):
    pool_a = {r["id"] for r in read_jsonl(pools_path) if r["pool"] == "A"}
    groups = [("human (pool A)", r["text"]) for r in read_jsonl(human_path) if r["id"] in pool_a]
    for r in read_jsonl(daigt_path):
        if r["label"] == "ai" and r["part"]:
            groups += [("daigt AI (all)", r["text"]), (f"daigt AI: {r['source']}", r["text"])]
    groups += [(f"new AI: {r['model_key']}", r["text"]) for r in read_jsonl(ai_path) if not r["drop_reasons"]]
    frame = pd.DataFrame([{"group": g, **features(t)} for g, t in groups])
    table = frame.groupby("group").agg(["median"]).droplevel(1, axis=1)
    table.insert(0, "n", frame.groupby("group").size())
    order = ["human (pool A)", "daigt AI (all)"] + sorted(i for i in table.index if i.startswith("new AI")) + sorted(
        i for i in table.index if i.startswith("daigt AI: "))
    return table.loc[order].round(2)
