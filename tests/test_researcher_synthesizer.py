"""Tests for the researcher and synthesizer agents."""

from __future__ import annotations

import pytest

from app.agents.researcher import Citation, ResearcherAgent, ResearchFinding
from app.agents.synthesizer import SynthesizerAgent, _renumber_finding
from app.rag.tools import DocumentRetrievalTool, ToolResult, WebSearchStubTool


class _StubTool:
    """A ResearchTool test double with canned, deterministic results."""

    name = "stub_tool"

    def __init__(self, results: list[ToolResult]) -> None:
        self._results = results

    def search(self, query: str, top_k: int = 3) -> list[ToolResult]:
        return self._results[:top_k]


# --- ResearcherAgent ---------------------------------------------------


def test_researcher_investigate_returns_grounded_answer_with_citations(mock_llm, vector_store):
    tool = DocumentRetrievalTool(vector_store)
    researcher = ResearcherAgent(mock_llm, tool)
    finding = researcher.investigate("What does the CAP theorem say?", top_k=3)

    assert isinstance(finding, ResearchFinding)
    assert finding.subquestion == "What does the CAP theorem say?"
    assert finding.answer
    assert finding.tool_name == "document_retrieval"
    assert len(finding.citations) > 0
    assert all(isinstance(c, Citation) for c in finding.citations)


def test_researcher_investigate_handles_no_evidence_gracefully(mock_llm):
    empty_tool = _StubTool([])
    researcher = ResearcherAgent(mock_llm, empty_tool)
    finding = researcher.investigate("What is quantum gravity?", top_k=3)

    assert finding.citations == []
    assert "no relevant evidence" in finding.answer.lower()


def test_researcher_investigate_rejects_empty_subquestion(mock_llm, vector_store):
    tool = DocumentRetrievalTool(vector_store)
    researcher = ResearcherAgent(mock_llm, tool)

    with pytest.raises(ValueError):
        researcher.investigate("   ", top_k=3)


def test_researcher_with_web_stub_tool_still_produces_a_labeled_answer(mock_llm):
    researcher = ResearcherAgent(mock_llm, WebSearchStubTool())
    finding = researcher.investigate("What is the weather like on Mars?", top_k=2)
    assert finding.tool_name == "web_search_stub"
    assert finding.answer  # mock heuristic should still extract *something*


# --- SynthesizerAgent / citation renumbering ----------------------------


def test_renumber_finding_shifts_local_citation_markers():
    finding = ResearchFinding(
        subquestion="Q1",
        answer="Fact one [1]. Fact two [2].",
        citations=[
            Citation(label=1, source="a.md", snippet="...", score=0.9),
            Citation(label=2, source="b.md", snippet="...", score=0.8),
        ],
    )
    rewritten, global_citations, next_start = _renumber_finding(finding, start=5)
    assert rewritten == "Fact one [5]. Fact two [6]."
    assert [c.label for c in global_citations] == [5, 6]
    assert [c.source for c in global_citations] == ["a.md", "b.md"]
    assert next_start == 7


def test_synthesizer_merges_multiple_findings_with_globally_unique_citations(mock_llm):
    findings = [
        ResearchFinding(
            subquestion="What is X?",
            answer="X is defined as A [1].",
            citations=[Citation(label=1, source="doc1.md", snippet="A definition", score=0.9)],
        ),
        ResearchFinding(
            subquestion="What is Y?",
            answer="Y depends on B [1].",
            citations=[Citation(label=1, source="doc2.md", snippet="B definition", score=0.8)],
        ),
    ]
    synthesizer = SynthesizerAgent(mock_llm)
    report = synthesizer.synthesize("What are X and Y?", findings)

    assert report.question == "What are X and Y?"
    assert report.report_markdown
    # Two findings, each with one citation, both locally numbered [1] --
    # after global renumbering there must be two distinct citation labels.
    assert [c.label for c in report.citations] == [1, 2]
    assert {c.source for c in report.citations} == {"doc1.md", "doc2.md"}


def test_synthesizer_handles_no_findings(mock_llm):
    synthesizer = SynthesizerAgent(mock_llm)
    report = synthesizer.synthesize("An unanswerable question?", [])
    assert report.citations == []
    assert report.report_markdown  # still produces *a* report, just says so
