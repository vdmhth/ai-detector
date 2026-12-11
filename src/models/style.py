"""Stylometric features of a cleaned essay. All are rates: length is set by the generation prompt, so it is not one."""

import re
import statistics
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD = re.compile(r"[A-Za-z']+")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
CONTRACTION = re.compile(r"[A-Za-z]'(?:t|s|re|ll|ve|m|d)\b", re.I)
REPEATED_PUNCT = re.compile(r"[!?.]{2,}")
SPACE_BEFORE_PUNCT = re.compile(r"\s[,.;:!?]")
FIRST_SINGULAR = {"i", "me", "my", "mine", "myself"}
FIRST_PLURAL = {"we", "us", "our", "ours", "ourselves"}
SECOND = {"you", "your", "yours", "yourself", "yourselves"}
MARKERS = {"however", "moreover", "furthermore", "additionally", "overall", "ultimately", "consequently",
           "therefore", "thus", "conclusion", "firstly", "secondly", "lastly", "finally", "importantly"}

FEATURES = ["word_len", "long_word_ratio", "ttr_200", "hapax_200", "sent_len_mean", "sent_len_sd",
            "lower_start_ratio", "stopword_ratio", "contraction_ratio", "lower_i_ratio", "first_singular_ratio",
            "first_plural_ratio", "second_person_ratio", "marker_100w", "commas_100w", "semicolons_100w",
            "colons_100w", "dashes_100w", "exclaims_100w", "questions_100w", "quotes_100w", "parens_100w",
            "repeated_punct_100w", "space_before_punct_100w", "caps_ratio", "all_caps_word_ratio", "digit_ratio"]


def style_features(text):
    words = WORD.findall(text)
    n = max(1, len(words))
    lower = [w.lower() for w in words]
    head = lower[:200]
    counts = Counter(head)
    sentences = [s for s in SENTENCE.split(text.strip()) if WORD.search(s)]
    lengths = [len(WORD.findall(s)) for s in sentences] or [0]
    letters = [c for c in text if c.isalpha()]
    per100 = lambda count: 100 * count / n
    return {
        "word_len": sum(map(len, words)) / n,
        "long_word_ratio": sum(len(w) > 8 for w in words) / n,
        "ttr_200": len(counts) / max(1, len(head)),
        "hapax_200": sum(c == 1 for c in counts.values()) / max(1, len(head)),
        "sent_len_mean": statistics.mean(lengths),
        "sent_len_sd": statistics.pstdev(lengths),
        "lower_start_ratio": sum(s.lstrip("\"'(")[:1].islower() for s in sentences) / max(1, len(sentences)),
        "stopword_ratio": sum(w in ENGLISH_STOP_WORDS for w in lower) / n,
        "contraction_ratio": len(CONTRACTION.findall(text)) / n,
        "lower_i_ratio": words.count("i") / n,
        "first_singular_ratio": sum(w in FIRST_SINGULAR for w in lower) / n,
        "first_plural_ratio": sum(w in FIRST_PLURAL for w in lower) / n,
        "second_person_ratio": sum(w in SECOND for w in lower) / n,
        "marker_100w": per100(sum(w in MARKERS for w in lower)),
        "commas_100w": per100(text.count(",")),
        "semicolons_100w": per100(text.count(";")),
        "colons_100w": per100(text.count(":")),
        "dashes_100w": per100(text.count(" - ")),
        "exclaims_100w": per100(text.count("!")),
        "questions_100w": per100(text.count("?")),
        "quotes_100w": per100(text.count('"')),
        "parens_100w": per100(text.count("(")),
        "repeated_punct_100w": per100(len(REPEATED_PUNCT.findall(text))),
        "space_before_punct_100w": per100(len(SPACE_BEFORE_PUNCT.findall(text))),
        "caps_ratio": sum(c.isupper() for c in letters) / max(1, len(letters)),
        "all_caps_word_ratio": sum(len(w) > 1 and w.isupper() for w in words) / n,
        "digit_ratio": sum(c.isdigit() for c in text) / max(1, len(text)),
    }


def style_matrix(texts):
    return np.array([[row[f] for f in FEATURES] for row in map(style_features, texts)], dtype=float)
