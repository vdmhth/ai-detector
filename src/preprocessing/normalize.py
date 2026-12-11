"""Text normalization applied identically to every class."""

import re
import unicodedata

# UTF-8 read as Latin-1/cp1252, maybe twice: a lead byte, then continuation bytes either raw (U+0080-U+00BF)
# or as the cp1252 characters of 0x80-0x9F.
_CP1252_HIGH = "ŒœŠšŸŽžƒˆ˜–—‘-„†-•…‰‹›€™"
MOJIBAKE = re.compile(f"(?:[Â-ô][\u0080-¿{_CP1252_HIGH}]+)+")

CHARACTERS = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "´": "'", "¨": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "–": " - ", "—": " - ", "―": " - ",
    # Unicode hyphens (gpt-oss uses U+2011, NFKC maps it to U+2010, not "-").
    "‐": "-", "‑": "-",
    "​": None, "‌": None, "‍": None, "⁠": None, "﻿": None, "­": None,
})


def _as_bytes(text):
    out = bytearray()
    for char in text:
        out += bytes([ord(char)]) if ord(char) < 256 else char.encode("cp1252")
    return bytes(out)


def _repair(match):
    text = match.group()
    for _ in range(3):
        try:
            fixed = _as_bytes(text).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        if fixed == text:
            break
        text = fixed
    return text


def _c1(char):
    # C1 controls are cp1252 punctuation saved as Latin-1; undefined ones are dropped.
    return bytes([ord(char)]).decode("cp1252", errors="ignore")


def normalize(text):
    """Unicode, punctuation, whitespace and paragraph form; words are never changed."""
    text = MOJIBAKE.sub(_repair, text)
    text = re.sub("[\u0080-\u009f]", lambda m: _c1(m.group()), text)
    text = unicodedata.normalize("NFKC", text.translate(CHARACTERS)).translate(CHARACTERS)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    # Any line break starts a paragraph; paragraphs are separated by exactly one blank line.
    lines = [line.strip() for line in text.split("\n")]
    return "\n\n".join(line for line in lines if line)
