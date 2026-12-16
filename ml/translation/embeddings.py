"""Shared, CPU-friendly representation for public text, without network calls."""
import re
import unicodedata
from functools import lru_cache
from zlib import crc32

import numpy as np

from .knowledge import ARTIFACTS, terms

ENCODER = ARTIFACTS / "knowledge" / "encoder.npy"
BUCKETS = 32768
DIM = 96
EXTRA_STOP = set("also would should more may its there has have had than their some into about much many been".split())


def words(text):
    return [word.removesuffix("s") if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word
            for word in terms(unicodedata.normalize("NFKC", text)) if word not in EXTRA_STOP]


@lru_cache(maxsize=50000)
def features(word):
    # Separate word and subword features. Give the exact token more weight.
    token = crc32(("w:" + word).encode()) % BUCKETS
    if len(word) < 5 or re.search(r"\d", word):
        return (token,) * 3
    padded = "^" + word + "$"
    return (token,) * 3 + tuple(crc32(padded[i:i+4].encode()) % BUCKETS for i in range(min(len(word)-1, 10)))


def ids(text):
    return [i for word in dict.fromkeys(words(text)) for i in features(word)]


def initial():
    return np.random.default_rng(7).standard_normal((BUCKETS, DIM), dtype=np.float32) * .1


def embed(text, weights):
    indices = ids(text)
    if not indices:
        return np.zeros(DIM, np.float32)
    vector = weights[indices].sum(axis=0)
    return vector / max(np.linalg.norm(vector), 1e-8)
