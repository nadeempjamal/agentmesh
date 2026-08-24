"""
A minimal numpy-based vector store with cosine-similarity search.

This intentionally avoids a heavy external vector database (Chroma, Pinecone,
Qdrant, ...) so the project has no services to stand up and no network
dependency: it is a few hundred lines of numpy, held in memory, rebuilt from
the markdown files in `data/sample_docs/` on process startup. That is more
than enough for a demo corpus of a few dozen chunks, and the interface below
(`add`, `search`) is the same shape you'd use against a real vector DB, so
swapping one in later is a localized change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.rag.embeddings import HashingEmbedder


@dataclass
class Chunk:
    """One retrievable unit of text plus provenance metadata."""

    id: str
    text: str
    source: str
    chunk_index: int
    title: str = ""

    def citation_label(self) -> str:
        return f"{self.source}#chunk{self.chunk_index}"


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass
class VectorStore:
    """In-memory vector index over a fixed set of text chunks."""

    embedder: HashingEmbedder = field(default_factory=HashingEmbedder)
    chunks: list[Chunk] = field(default_factory=list)
    _matrix: np.ndarray | None = field(default=None, init=False, repr=False)

    def add(self, chunks: list[Chunk]) -> None:
        """Add chunks to the store and (re)build the embedding matrix."""
        if not chunks:
            return
        self.chunks.extend(chunks)
        self._rebuild_matrix()

    def _rebuild_matrix(self) -> None:
        if not self.chunks:
            self._matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)
            return
        self._matrix = self.embedder.embed_batch([c.text for c in self.chunks])

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, top_k: int = 3) -> list[ScoredChunk]:
        """Return the top_k chunks most similar to `query` by cosine similarity.

        Since both the corpus vectors and the query vector are L2-normalized,
        cosine similarity reduces to a plain dot product, which is why this
        is a single matrix-vector multiply.
        """
        if not self.chunks or self._matrix is None or len(self._matrix) == 0:
            return []
        if not query or not query.strip():
            return []
        query_vec = self.embedder.embed(query)
        if np.linalg.norm(query_vec) == 0:
            return []
        scores = self._matrix @ query_vec  # cosine similarity (both sides unit-norm)
        top_k = max(0, min(top_k, len(scores)))
        if top_k == 0:
            return []
        # argsort descending, stable enough for a demo-sized corpus
        top_indices = np.argsort(-scores)[:top_k]
        results = [
            ScoredChunk(chunk=self.chunks[i], score=float(scores[i]))
            for i in top_indices
            if scores[i] > 0.0
        ]
        return results


_HEADING_ONLY_RE = re.compile(r"^#{1,6}\s+\S.*$")


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into overlapping character-window chunks.

    Splits are aligned to paragraph boundaries where possible so chunks stay
    readable, falling back to a hard character split for any single
    paragraph longer than `chunk_size`.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    # Drop paragraphs that are *only* a markdown heading ("# Title", "## Sub").
    # Headings are structural, not prose -- leaving them in makes the
    # extractive-answer heuristic pick up fragments like "## Raft Raft was
    # designed..." since a heading has no sentence-ending punctuation to
    # separate it from the paragraph that follows. Section context is not
    # lost: `load_documents_from_dir` records the document's top heading
    # separately as `Chunk.title`.
    paragraphs = [p for p in paragraphs if not _HEADING_ONLY_RE.match(p)]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        # Flush what we have so far.
        if current:
            chunks.append(current)
            # start next chunk with overlap tail of the previous chunk
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
        else:
            current = para

        # If a single paragraph itself exceeds chunk_size, hard-split it.
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size])
            current = current[chunk_size - overlap :]

    if current:
        chunks.append(current)
    return chunks


def load_documents_from_dir(directory: str | Path) -> VectorStore:
    """Build a VectorStore by chunking every .md/.txt file in `directory`."""
    directory = Path(directory)
    store = VectorStore()
    all_chunks: list[Chunk] = []

    paths = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        title = _extract_title(raw, fallback=path.stem)
        pieces = chunk_text(raw)
        for idx, piece in enumerate(pieces):
            all_chunks.append(
                Chunk(
                    id=f"{path.stem}-{idx}",
                    text=piece,
                    source=path.name,
                    chunk_index=idx,
                    title=title,
                )
            )

    store.add(all_chunks)
    return store


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
    return fallback
