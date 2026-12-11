"""Load the rows of one scenario part with their text and binary target y (1 = AI)."""

import pandas as pd

from ..io import read_jsonl

TABLES = {"human": "data/interim/clean/human.jsonl", "daigt": "data/interim/daigt/daigt.jsonl",
          "ai": "data/interim/clean/ai.jsonl"}


def load_texts(tables=TABLES):
    return {(table, row["id"]): row["text"] for table, path in tables.items() for row in read_jsonl(path)}


def load_split(assignments, texts, scenario, part, fold=None):
    rows = assignments[(assignments["scenario"] == scenario) & (assignments["part"] == part)]
    if fold is not None:
        rows = rows[rows["fold"] == fold]
    rows = rows.copy()
    rows["text"] = [texts[(t, i)] for t, i in zip(rows["table"], rows["id"])]
    rows["y"] = (rows["label"] == "ai").astype(int)
    return rows.reset_index(drop=True)


def read_assignments(path="data/processed/assignments.parquet"):
    return pd.read_parquet(path)
