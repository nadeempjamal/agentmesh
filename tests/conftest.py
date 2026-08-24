"""Shared pytest fixtures.

Crucially, this file removes ANTHROPIC_API_KEY from the environment before
anything imports `app.main` (which builds its LLM client at import time),
so the test suite always exercises the deterministic MockLLMClient path --
regardless of what happens to be set in whatever environment `pytest` runs
in. This keeps tests hermetic, fast, and free of any network calls.
"""

from __future__ import annotations

import os

os.environ.pop("ANTHROPIC_API_KEY", None)

from pathlib import Path

import pytest

from app.llm.mock_client import MockLLMClient
from app.rag.vector_store import load_documents_from_dir

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = REPO_ROOT / "data" / "sample_docs"


@pytest.fixture(scope="session")
def sample_docs_dir() -> Path:
    return SAMPLE_DOCS_DIR


@pytest.fixture(scope="session")
def vector_store():
    """A real VectorStore built from the shipped sample_docs corpus."""
    return load_documents_from_dir(SAMPLE_DOCS_DIR)


@pytest.fixture()
def mock_llm() -> MockLLMClient:
    return MockLLMClient()
