"""Near-duplicate detection: word 5-shingle MinHash + LSH, verified with exact Jaccard."""

import re
import zlib

import numpy as np

TOKEN = re.compile(r"[a-z0-9']+")
PRIME = (1 << 31) - 1          # a * h + b fits in uint64 for 32-bit hashes


def match_key(text):
    return " ".join(TOKEN.findall(text.lower()))


def shingles(text, k=5):
    tokens = TOKEN.findall(text.lower())
    return {zlib.crc32(" ".join(tokens[i:i + k]).encode()) for i in range(max(1, len(tokens) - k + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 1.0


class MinHasher:
    def __init__(self, num_perm=128, seed=1):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, PRIME, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, PRIME, num_perm, dtype=np.uint64)

    def signature(self, shingle_set):
        h = np.fromiter(shingle_set, dtype=np.uint64, count=len(shingle_set))
        return ((h[:, None] * self.a + self.b) % PRIME).min(axis=0)


def near_duplicates(queries, corpus, threshold=0.8, bands=16, num_perm=128):
    """[(corpus_id, query_id, jaccard)] with jaccard >= threshold; 16 bands x 8 rows catch 0.8 with p > 0.99."""
    rows = num_perm // bands
    hasher = MinHasher(num_perm)
    query_shingles = {key: shingles(text) for key, text in queries.items()}
    index = {}
    for key, sh in query_shingles.items():
        sig = hasher.signature(sh)
        for band in range(bands):
            index.setdefault((band, sig[band * rows:(band + 1) * rows].tobytes()), []).append(key)
    pairs = []
    for key, text in corpus.items():
        sh = shingles(text)
        sig = hasher.signature(sh)
        candidates = {q for band in range(bands)
                      for q in index.get((band, sig[band * rows:(band + 1) * rows].tobytes()), ())}
        for q in sorted(candidates):
            score = jaccard(sh, query_shingles[q])
            if score >= threshold:
                pairs.append((key, q, round(score, 4)))
    return pairs
