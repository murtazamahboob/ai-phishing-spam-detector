"""Text tokenisation and TF-IDF vectorisation, from scratch."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens of length >= 2."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2]


class TfidfVectorizer:
    """Dense TF-IDF vectorizer over a fixed vocabulary.

    tf = log(1 + count), idf = log((1 + N) / (1 + df)) + 1, then each
    document vector is L2-normalised. Deterministic: vocabulary order is
    sorted, so two fits on the same corpus give identical vectors.
    """

    def __init__(self, max_features: int = 400) -> None:
        self.max_features = max_features
        self.vocabulary: list[str] = []
        self._index: dict[str, int] = {}
        self._idf: list[float] = []

    def fit(self, docs: list[str]) -> "TfidfVectorizer":
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(tokenize(doc)))
        # Most frequent first for the cap, then sorted for determinism.
        ranked = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))
        kept = sorted(tok for tok, _ in ranked[: self.max_features])
        self.vocabulary = kept
        self._index = {tok: i for i, tok in enumerate(kept)}
        n = len(docs)
        self._idf = [math.log((1 + n) / (1 + df[tok])) + 1.0 for tok in kept]
        return self

    def transform_one(self, doc: str) -> list[float]:
        counts = Counter(t for t in tokenize(doc) if t in self._index)
        vec = [0.0] * len(self.vocabulary)
        for tok, c in counts.items():
            i = self._index[tok]
            vec[i] = math.log(1 + c) * self._idf[i]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def transform(self, docs: list[str]) -> list[list[float]]:
        return [self.transform_one(d) for d in docs]

    def count_vector(self, doc: str) -> list[int]:
        """Raw token counts aligned to the vocabulary (for Naive Bayes)."""
        counts = Counter(t for t in tokenize(doc) if t in self._index)
        return [counts.get(tok, 0) for tok in self.vocabulary]
