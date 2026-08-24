"""Tests for the numpy-based vector store and text chunking logic."""

from __future__ import annotations

import numpy as np
import pytest

from app.rag.embeddings import HashingEmbedder, tokenize
from app.rag.vector_store import Chunk, VectorStore, chunk_text, load_documents_from_dir


# --- tokenize / embeddings -------------------------------------------------


def test_tokenize_lowercases_and_drops_stopwords():
    tokens = tokenize("The Quick Brown Fox and the Lazy Dog")
    assert "the" not in tokens
    assert "and" not in tokens
    assert "quick" in tokens
    assert "brown" in tokens


def test_tokenize_empty_string_returns_empty_list():
    assert tokenize("") == []
    assert tokenize("   ") == []


def test_hashing_embedder_is_deterministic():
    embedder = HashingEmbedder(dim=128)
    v1 = embedder.embed("distributed systems and consensus algorithms")
    v2 = embedder.embed("distributed systems and consensus algorithms")
    assert np.allclose(v1, v2)


def test_hashing_embedder_output_is_unit_normalized():
    embedder = HashingEmbedder(dim=128)
    v = embedder.embed("caching strategies and invalidation")
    norm = np.linalg.norm(v)
    assert norm == pytest.approx(1.0, abs=1e-5)


def test_hashing_embedder_empty_text_gives_zero_vector():
    embedder = HashingEmbedder(dim=64)
    v = embedder.embed("")
    assert np.allclose(v, np.zeros(64))


def test_hashing_embedder_rejects_nonpositive_dim():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


def test_similar_texts_have_higher_cosine_similarity_than_unrelated_texts():
    embedder = HashingEmbedder(dim=512)
    a = embedder.embed("Raft leader election uses randomized timeouts")
    b = embedder.embed("Leader election in Raft relies on randomized election timeouts")
    c = embedder.embed("Bananas are a good source of potassium")
    assert float(np.dot(a, b)) > float(np.dot(a, c))


# --- chunk_text --------------------------------------------------------


def test_chunk_text_splits_long_text_into_multiple_chunks():
    paragraph = "Sentence about distributed systems. " * 40  # long single paragraph
    text = f"{paragraph}\n\n{paragraph}"
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 200 + 1  # allow a hair of slack from strip()


def test_chunk_text_short_text_returns_single_chunk():
    text = "This is a short document that fits in one chunk easily."
    chunks = chunk_text(text, chunk_size=900, overlap=150)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_empty_text_returns_no_chunks():
    assert chunk_text("   \n\n  ") == []


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=10, overlap=-1)


# --- VectorStore --------------------------------------------------------


def _make_store() -> VectorStore:
    store = VectorStore(embedder=HashingEmbedder(dim=256))
    store.add(
        [
            Chunk(id="a-0", text="The CAP theorem trades off consistency and availability during a network partition.", source="a.md", chunk_index=0),
            Chunk(id="b-0", text="Raft is a consensus algorithm used for leader election and log replication.", source="b.md", chunk_index=0),
            Chunk(id="c-0", text="Bananas, apples, and oranges are common fruits found in grocery stores.", source="c.md", chunk_index=0),
        ]
    )
    return store


def test_vector_store_search_ranks_relevant_chunk_first():
    store = _make_store()
    results = store.search("What does the CAP theorem say about network partitions?", top_k=3)
    assert len(results) >= 1
    assert results[0].chunk.source == "a.md"


def test_vector_store_search_respects_top_k():
    store = _make_store()
    results = store.search("consensus and replication", top_k=1)
    assert len(results) <= 1


def test_vector_store_search_empty_query_returns_no_results():
    store = _make_store()
    assert store.search("", top_k=3) == []
    assert store.search("   ", top_k=3) == []


def test_vector_store_search_on_empty_store_returns_no_results():
    store = VectorStore(embedder=HashingEmbedder(dim=64))
    assert store.search("anything", top_k=3) == []


def test_vector_store_len_reflects_added_chunks():
    store = _make_store()
    assert len(store) == 3


def test_chunk_citation_label_format():
    chunk = Chunk(id="x-2", text="hello", source="doc.md", chunk_index=2)
    assert chunk.citation_label() == "doc.md#chunk2"


# --- load_documents_from_dir (integration with the real shipped corpus) --


def test_load_documents_from_dir_builds_nonempty_store(vector_store):
    assert len(vector_store) > 0
    sources = {c.source for c in vector_store.chunks}
    assert "01_cap_theorem.md" in sources
    assert len(sources) >= 5  # the repo ships at least 5 sample docs


def test_load_documents_from_dir_extracts_titles(vector_store):
    cap_chunks = [c for c in vector_store.chunks if c.source == "01_cap_theorem.md"]
    assert cap_chunks
    assert cap_chunks[0].title == "The CAP Theorem"


def test_real_corpus_retrieval_is_topically_relevant(vector_store):
    results = vector_store.search("How does Raft leader election work?", top_k=3)
    assert results
    top_sources = {r.chunk.source for r in results}
    assert "02_consensus_algorithms.md" in top_sources
