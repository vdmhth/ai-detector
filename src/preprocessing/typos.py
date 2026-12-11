"""Typo injection for the diagnostic test sets (does a detector read typos as human?): the same rate in every class,
seeded by essay id. `[NAME]` is never touched."""

import hashlib
import random
import re

TYPO_RATE = 0.01  # share of words; the human EDA found 1.9% unknown words
WORD = re.compile(r"\b(?:[A-Za-z]{3,}|I)\b")
KEY_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")


def seed_of(essay_id):
    return int(hashlib.sha256(str(essay_id).encode("utf-8")).hexdigest()[:12], 16)


def _neighbour(char, rnd):
    for row in KEY_ROWS:
        i = row.find(char.lower())
        if i >= 0:
            new = rnd.choice(row[max(0, i - 1):i] + row[i + 1:i + 2])
            return new.upper() if char.isupper() else new
    return char


def _typo(word, rnd):
    if word == "I":
        return "i"
    i = rnd.randrange(len(word) - 1)
    operation = rnd.choice(("swap", "delete", "duplicate", "neighbour"))
    if operation == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if operation == "delete":
        return word[:i] + word[i + 1:]
    if operation == "duplicate":
        return word[:i + 1] + word[i:]
    return word[:i] + _neighbour(word[i], rnd) + word[i + 1:]


def inject_typos(text, rate=TYPO_RATE, seed=0):
    rnd = random.Random(seed)
    parts = re.split(r"(\[NAME\])", text)
    for k in range(0, len(parts), 2):
        parts[k] = WORD.sub(lambda m: _typo(m.group(), rnd) if rnd.random() < rate else m.group(), parts[k])
    return "".join(parts)


def with_typos(rows, rate=TYPO_RATE):
    """Copy of `rows` (id, text) with typos, seeded by id."""
    rows = rows.copy()
    rows["text"] = [inject_typos(text, rate, seed_of(i)) for text, i in zip(rows["text"], rows["id"])]
    return rows
