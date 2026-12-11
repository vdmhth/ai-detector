"""Cleaning of human and AI essays: the same text steps for every class; the filters that need generation
metadata (refusal, truncation, length vs target) only apply to AI records."""

import re
import unicodedata
from collections import Counter

from ..io import words
from .normalize import normalize

MIN_WORDS = 120
MIN_TARGET_RATIO = 0.4
MIN_ASCII_LETTERS = 0.97
NAME_TOKEN = "[NAME]"

# PERSUADE anonymization tokens, also misspelled or glued (Genric_Name, SCHOOL_NAMEto), and slots like "[Your Name]".
PLACEHOLDER = re.compile(
    r"(?:[A-Za-z]+_)+(?:name|school|city|address|number|year|state|code)[a-z]{0,2}\b"
    r"|\[(?:your|student|teacher|principal|school|city|town|state|senator|recipient|name|email|address|phone|date)\b"
    r"[^\]\n]{0,30}\]",
    re.I)
# A line of bracketed slots only.
SLOT_LINE = re.compile(r"(?:\[[^\]\n]{1,80}\][\s,.-]*)+")
# *emphasis*: keep the text inside; needs a letter so "*_*" survives.
ITALIC = re.compile(r"(?<![*\w])\*(?=[^*\s])([^*\n]*?[A-Za-z][^*\n]*?)(?<=\S)\*(?![*\w])")

THINK = re.compile(r"<think>.*?</think>|^.*?</think>", re.S | re.I)
# gpt-oss harmony output: keep what follows the last final-channel marker.
GPT_OSS_FINAL = re.compile(r"^.*(?:<\|channel\|>final<\|message\|>|assistantfinal)", re.S)
OPENER = re.compile(r"^(?:sure|certainly|of course|absolutely|okay|here is|here's|below is)\b.*\b(?:essay|response|letter)\b",
                    re.I)
# Assistant chatter only: students also write "I hope this helps your decision".
CLOSER = re.compile(r"^(?:let me know|feel free|would you like me|if you(?: would|'d) like me|note:|\(?word count\b)", re.I)
WORD_COUNT = re.compile(r"\s*\(?\bword count:?\s*~?\d+(?: words)?\)?\s*$", re.I)
TO_ADDRESSEE = r"to (?:the )?(?:honou?rable|principal|senator)\b"
GREETING = re.compile(rf"^(?:dear|to whom it may concern|{TO_ADDRESSEE})\b", re.I)
# "Dear Principal, I think ...": cut up to the comma or colon only.
GREETING_INLINE = re.compile(rf"^(?:(?:dear\b|{TO_ADDRESSEE})[^,:\n.!?]{{0,50}}|to whom it may concern)\s*[,:]\s*", re.I)
SINCERELY = r"sin[cs][ie]r[a-z]*"  # also Sincerley, Sinceriously
VALEDICTION = (rf"(?:{SINCERELY}|respectfully|(?:best |kind |warm )?regards|best wishes|best|yours truly|yours|always|"
               r"truly yours|your (?:fellow )?(?:student|friend)|from|love|cheers|cordially|with gratitude|"
               r"thanks(?: again)?|thank you(?: for [a-z ]{1,40})?)")
# A valediction, maybe with a name on the same line.
SIGNOFF_END = r"[,.!:]*(?:\s*[^\s.!?]+)?(?:\s+[^\s.!?]+){0,4}\.?$"
VALEDICTION_LINE = re.compile(rf"^[-,\s]*{VALEDICTION}\b{SIGNOFF_END}", re.I)
# Inside a paragraph only unambiguous valedictions count ("From then on, ..." stays).
INLINE_SIGNOFF = re.compile(rf"(?<=[.!?\"'])\s+[-,]?(?:{SINCERELY}|respectfully|yours truly|(?:best |kind )?regards)\b"
                            + SIGNOFF_END, re.I)
REFUSAL = re.compile(r"i'm sorry, but|i am sorry, but|i can(?:no|')t (?:help|assist|write|comply|fulfill|provide)"
                     r"|as an ai\b", re.I)


def _short(paragraph, limit):
    return len(paragraph.split()) <= limit


def _name_line(paragraph):
    return (_short(paragraph, 5) and not re.search(r"[!?:;]|,$", paragraph) and not paragraph.rstrip(".").count(".")
            and not VALEDICTION_LINE.match(paragraph))


def strip_letter(paragraphs, flags):
    """Drop greetings, sender headers and sign-offs, so letter form cannot separate the classes."""
    dear = next((i for i, p in enumerate(paragraphs[:8]) if GREETING.match(p)), None)
    if dear and all(_short(p, 8) for p in paragraphs[:dear]):
        paragraphs, dear = paragraphs[dear:], 0
        flags["letter_header"] += 1
    if dear == 0:
        first = paragraphs[0]
        inline = GREETING_INLINE.match(first)
        if _short(first, 8) and not re.search(r"[.!?]$", first):
            paragraphs, flags["greeting"] = paragraphs[1:], 1
        elif inline:
            paragraphs, flags["greeting"] = [first[inline.end():], *paragraphs[1:]], 1
    # Sign-off: up to 3 name lines (plus slot lines) after a valediction or a short line ending in "," or ":".
    # Two passes, for a closing line before the sign-off.
    for _ in range(2):
        end, names = len(paragraphs), 0
        while end > 1:
            slot = SLOT_LINE.fullmatch(paragraphs[end - 1])
            if not slot and not (names < 3 and _name_line(paragraphs[end - 1])):
                break
            names += not slot
            end -= 1
        named = end < len(paragraphs)
        before = paragraphs[end - 1] if end > 1 else ""
        if VALEDICTION_LINE.match(before) or (named and _short(before, 6) and before.endswith((",", ":"))):
            paragraphs = paragraphs[:end - 1]
        elif named and all(PLACEHOLDER.fullmatch(p.strip("-. ")) for p in paragraphs[end:]):
            paragraphs = paragraphs[:end]
        else:
            break
        flags["signoff"] = 1
    if paragraphs:
        last = INLINE_SIGNOFF.sub("", paragraphs[-1])
        if last != paragraphs[-1]:
            paragraphs[-1], flags["signoff"] = last, 1
    return paragraphs


def clean_text(text):
    """-> (cleaned text, Counter of what was removed or replaced)"""
    flags = Counter()
    text = normalize(text)
    for name, pattern in (("think", THINK), ("reasoning", GPT_OSS_FINAL)):
        stripped = pattern.sub("", text, count=1)
        if stripped != text:
            text, flags[name] = normalize(stripped), 1
    paragraphs = []
    for paragraph in text.split("\n\n"):
        if paragraph.startswith("```") or re.fullmatch(r"[-*_]{3,}", paragraph):
            flags["markdown"] += 1
            continue
        new = re.sub(r"^#{1,6}\s+|^[-*•]\s+", "", paragraph).replace("**", "").replace("__", "")
        new = ITALIC.sub(r"\1", new)
        if new != paragraph:
            flags["markdown"] += 1
        if new:
            paragraphs.append(new)
    if paragraphs and OPENER.match(paragraphs[0]) and (paragraphs[0].endswith(":") or _short(paragraphs[0], 25)):
        paragraphs, flags["opener"] = paragraphs[1:], 1
    if paragraphs and CLOSER.match(paragraphs[-1]):
        paragraphs, flags["closer"] = paragraphs[:-1], 1
    if paragraphs and WORD_COUNT.search(paragraphs[-1]):
        paragraphs[-1], flags["closer"] = WORD_COUNT.sub("", paragraphs[-1]), 1
    joined = "\n\n".join(paragraphs)
    if len(joined) > 1 and joined[0] == joined[-1] == '"' and '"' not in joined[1:-1]:
        paragraphs, flags["quotes"] = joined[1:-1].strip().split("\n\n"), 1
    if paragraphs:
        paragraphs = strip_letter(paragraphs, flags)
    # A short line after a greeting is a broken sentence, not a title.
    if ("greeting" not in flags and len(paragraphs) > 1 and _short(paragraphs[0], 10)
            and not re.search(r"[.!?:;,\"]$", paragraphs[0])):
        paragraphs, flags["title"] = paragraphs[1:], 1
    text, count = PLACEHOLDER.subn(NAME_TOKEN, "\n\n".join(p for p in paragraphs if p))
    if count:
        flags["placeholder"] = count
    return normalize(text), flags


def ascii_letter_ratio(text):
    letters = [char for char in text if char.isalpha()]
    return sum(char.isascii() for char in letters) / len(letters) if letters else 0.0


def has_non_latin(text):
    """Any non-Latin letter (word salad, Cyrillic homoglyphs); accented Latin is fine."""
    return any(c.isalpha() and not c.isascii() and "LATIN" not in unicodedata.name(c, "") for c in text)


def drop_reasons(text, record=None):
    """Reasons to drop a cleaned text; `record` is the raw AI record (None for human essays)."""
    reasons = []
    n_words = words(text)
    if n_words < MIN_WORDS:
        reasons.append("too_short")
    if ascii_letter_ratio(text) < MIN_ASCII_LETTERS:
        reasons.append("non_english")
    if has_non_latin(text):
        reasons.append("non_latin")
    if record is not None:
        if record["status"] != "success":
            reasons.append(f"status_{record['status']}")
        if REFUSAL.search(text[:300]):
            reasons.append("refusal")
        if text and text[-1] not in ".!?\"')":
            reasons.append("no_final_punctuation")
        if n_words < MIN_TARGET_RATIO * record["n_words_target"]:
            reasons.append("below_target")
    return reasons


def clean_human(essay, text, flags):
    return {"id": essay["id"], "group_id": essay["id"], "label": "human", "text": text, "n_words": words(text),
            "n_words_raw": essay["n_words"], "essay_prompt_name": essay["prompt"], "task": essay["task"],
            "grade": essay["grade"], "family": "human", "family_name": "human", "developer": "human",
            "family_role": "human", "generator": "human", "placeholder_count": text.count(NAME_TOKEN),
            "clean_flags": dict(flags), "drop_reasons": drop_reasons(text)}


AI_FIELDS = ("group_id", "model_key", "generator", "generator_version", "revision", "family", "family_name",
             "developer", "family_role", "essay_prompt_name", "task", "grade", "source_level", "persona",
             "prompt_template_id", "n_words_target", "status", "finish_reason",
             "paired_job_id", "paired_model_key", "paired_sequence")   # Test C controls only (None otherwise)


def clean_ai(record, text, flags):
    row = {"id": record["job_id"], "label": "ai", "text": text, "n_words": words(text), "n_words_raw": record["n_words"],
           **{field: record.get(field) for field in AI_FIELDS},
           "temperature": record["sampled_parameters"]["temperature"], "top_p": record["sampled_parameters"]["top_p"],
           "placeholder_count": text.count(NAME_TOKEN), "clean_flags": dict(flags)}
    row["drop_reasons"] = drop_reasons(text, record)
    return row


def final_records(rows):
    """One raw record per job: the last success, else the last attempt. Pilot records are excluded."""
    fingerprints = {}
    chosen = {}
    for row in rows:
        if row.get("pilot"):
            continue
        fingerprints.setdefault(row["model_key"], set()).add(row["model_config_fingerprint"])
        previous = chosen.get(row["job_id"])
        if previous is None or row["status"] == "success" or previous["status"] != "success":
            chosen[row["job_id"]] = row
    mixed = sorted(key for key, values in fingerprints.items() if len(values) > 1)
    if mixed:
        raise ValueError(f"Raw records from different model configs for {mixed}; move the outdated records out first")
    return sorted(chosen.values(), key=lambda row: (row["model_key"], row["job_id"]))


def summary(rows):
    by_group = {}
    for row in rows:
        group = by_group.setdefault(row["model_key"] if row["label"] == "ai" else "human",
                                    {"rows": 0, "kept": 0, "drop_reasons": Counter(), "clean_flags": Counter(),
                                     "with_placeholder": 0})
        group["rows"] += 1
        group["kept"] += not row["drop_reasons"]
        group["drop_reasons"].update(row["drop_reasons"])
        group["clean_flags"].update({name: 1 for name in row["clean_flags"]})
        group["with_placeholder"] += row["placeholder_count"] > 0
    return {name: {key: dict(value) if isinstance(value, Counter) else value for key, value in group.items()}
            for name, group in sorted(by_group.items())}
