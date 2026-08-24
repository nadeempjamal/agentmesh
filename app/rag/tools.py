"""
Pluggable research tools.

Each researcher sub-agent is handed one `ResearchTool`. Today there are two:

  * `DocumentRetrievalTool` -- real RAG over the local vector store built
    from `data/sample_docs/`.
  * `WebSearchStubTool` -- a stand-in for a real web search API (Bing,
    Tavily, SerpAPI, ...). It returns deterministic, clearly-labeled
    synthetic results so the orchestration flow can be demoed end to end
    without any external API key. Swapping in a real search API means
    implementing this same `ResearchTool` protocol and pointing the
    researcher agent at it -- no other code changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from app.rag.vector_store import ScoredChunk, VectorStore


@dataclass
class ToolResult:
    """A single piece of retrieved evidence, tool-agnostic."""

    text: str
    source: str
    score: float


class ResearchTool(Protocol):
    """Anything a researcher agent can call to gather evidence for a sub-question."""

    name: str

    def search(self, query: str, top_k: int = 3) -> list[ToolResult]: ...


class DocumentRetrievalTool:
    """Wraps a VectorStore as a ResearchTool (real RAG retrieval)."""

    name = "document_retrieval"

    def __init__(self, store: VectorStore) -> None:
        self._store = store

    def search(self, query: str, top_k: int = 3) -> list[ToolResult]:
        scored: list[ScoredChunk] = self._store.search(query, top_k=top_k)
        return [
            ToolResult(text=sc.chunk.text, source=sc.chunk.citation_label(), score=sc.score)
            for sc in scored
        ]


class WebSearchStubTool:
    """A stub web-search tool that requires no API key and no network access.

    It returns a small number of synthetic, clearly labeled placeholder
    results. This keeps the multi-tool architecture demonstrable (a
    researcher can be configured to use "the web" as opposed to "local
    docs") without pretending to hit a real search index.
    """

    name = "web_search_stub"

    def search(self, query: str, top_k: int = 3) -> list[ToolResult]:
        result = ToolResult(
            text=(
                f"[stub web result] No live web search is configured in this demo. "
                f"In a production build, this tool would call a real search API "
                f"(e.g. Bing, Tavily, SerpAPI) with the query '{query}' and return "
                f"ranked snippets here. Swap `WebSearchStubTool` for a real "
                f"implementation of `ResearchTool` to enable it."
            ),
            source="web_search_stub://placeholder",
            score=0.0,
        )
        return [result][:top_k]
