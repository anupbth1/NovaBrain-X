"""Deterministic hashed n-gram embedder and lexical helpers for memory search.

No external embedding model is required.  Features (lower-cased words, word
bigrams, character 4-grams) are hashed with BLAKE2b into ``dim`` signed buckets
and L2-normalised.  Deterministic across processes and machines (unlike
Python's built-in ``hash``).
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")
_SPACE_RE = re.compile(r"\s+")

STOPWORDS = frozenset(
    """a an the is are was were be been being am do does did of in on at to for from by with about as into
    and or but if then than so that this these those it its it's there here what which who whom whose when
    where why how please tell me my your our their his her he she they them we you i can could would should
    will shall may might must have has had not no yes""".split()
)


def normalize_text(text: str) -> str:
    return _SPACE_RE.sub(" ", text.strip().lower())


def _stem(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def word_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    """Lower-cased content words (stopwords removed), lightly singularised."""
    return [_stem(tok) for tok in word_tokens(text) if tok not in STOPWORDS and len(tok) > 1]


def lexical_coverage(query: str, text: str) -> float:
    """Fraction of query content tokens that appear in ``text`` (0..1)."""
    q = set(content_tokens(query))
    if not q:
        return 0.0
    d = set(content_tokens(text))
    return len(q & d) / len(q)


def _hash_feature(feature: str, sign_bit: int = 0) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    index = value & 0x7FFFFFFF
    sign = 1.0 if ((value >> (31 + sign_bit)) & 1) == 0 else -1.0
    return index, sign


class HashedNgramEmbedder:
    def __init__(self, dim: int = 128):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)

    def features(self, text: str) -> dict[str, float]:
        words = word_tokens(text)
        feats: dict[str, float] = {}
        for w in words:
            feats[f"w:{w}"] = feats.get(f"w:{w}", 0.0) + 1.0
        for a, b in zip(words, words[1:]):
            key = f"b:{a}_{b}"
            feats[key] = feats.get(key, 0.0) + 0.7
        for w in words:
            padded = f"<{w}>"
            if len(padded) < 4:
                continue
            for i in range(len(padded) - 3):
                key = f"c:{padded[i:i+4]}"
                feats[key] = feats.get(key, 0.0) + 0.25
        return feats

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature, weight in self.features(text).items():
            h = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(h, "little")
            index = value % self.dim
            sign = 1.0 if ((value >> 63) & 1) == 0 else -1.0
            # sublinear term frequency keeps repeated boilerplate from dominating
            vec[index] += sign * math.log1p(weight)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.astype(np.float32)

    def embed_batch(self, texts: Iterable[str]) -> np.ndarray:
        rows = [self.embed(t) for t in texts]
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack(rows, axis=0).astype(np.float32)
