"""
A tiny, dependency-free text embedder.

We deliberately avoid calling out to an external embeddings API (OpenAI,
Cohere, etc.) so that the whole retrieval pipeline works completely offline,
with zero API keys, on a laptop with no GPU. The technique is the classic
"hashing trick": each token is hashed into one of `dim` buckets, weighted by
term frequency, and the resulting vector is L2-normalized so that cosine
similarity behaves sensibly. This is essentially a fixed, unlearned
bag-of-words embedding -- it captures lexical overlap well (which is exactly
what a small, topically coherent demo corpus needs) even though it has none
of the semantic generalization a trained embedding model would provide.

If you want higher-quality retrieval, swap this module out for a real
embedding model (sentence-transformers locally, or an API call) behind the
same `embed(text) -> np.ndarray` interface -- nothing else in the RAG layer
needs to change.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    """
    a an the of to in on for and or is are was were be been being this that
    these those it its as at by from with without into over under again
    further then once here there when where why how all any both each few
    more most other some such no nor not only own same so than too very
    can will just don should now if but not
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, and drop common stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def _hash_token(token: str, dim: int) -> int:
    # md5 gives a stable hash across Python processes/runs (unlike the
    # built-in `hash()`, which is randomized per-process by default).
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % dim


class HashingEmbedder:
    """Deterministic bag-of-words embedder using feature hashing.

    Produces a fixed-dimensional, L2-normalized vector for any input text,
    with no training step, no vocabulary file, and no network access.
    """

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        if not tokens:
            return vec
        counts = Counter(tokens)
        for token, count in counts.items():
            idx = _hash_token(token, self.dim)
            # log-dampened term frequency, similar in spirit to TF-IDF's TF term
            vec[idx] += 1.0 + np.log(count)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)
