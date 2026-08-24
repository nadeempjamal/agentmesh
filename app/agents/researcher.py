"""The researcher agent: investigates one sub-question using a pluggable tool."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.agents.prompts import RESEARCHER_SYSTEM, build_researcher_prompt
from app.llm.base import LLMClient
from app.rag.tools import ResearchTool, ToolResult

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")


@dataclass
class Citation:
    label: int
    source: str
    snippet: str
    score: float


@dataclass
class ResearchFinding:
    subquestion: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    tool_name: str = ""


def _truncate(text: str, max_len: int = 220) -> str:
    text = " ".join(text.split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


class ResearcherAgent:
    """Answers a single sub-question by retrieving evidence via `tool` and
    asking the LLM to write a cited answer from that evidence alone.
    """

    def __init__(self, llm: LLMClient, tool: ResearchTool) -> None:
        self.llm = llm
        self.tool = tool

    def investigate(self, subquestion: str, top_k: int = 4) -> ResearchFinding:
        if not subquestion or not subquestion.strip():
            raise ValueError("subquestion must be non-empty")

        results: list[ToolResult] = self.tool.search(subquestion, top_k=top_k)

        all_citations = [
            Citation(label=i + 1, source=r.source, snippet=_truncate(r.text), score=r.score)
            for i, r in enumerate(results)
        ]

        if not results:
            return ResearchFinding(
                subquestion=subquestion,
                answer=(
                    "No relevant evidence was found for this sub-question using "
                    f"the '{self.tool.name}' tool."
                ),
                citations=[],
                tool_name=self.tool.name,
            )

        evidence = [(str(i + 1), r.source, r.text) for i, r in enumerate(results)]
        prompt = build_researcher_prompt(subquestion, evidence)
        answer = self.llm.complete(RESEARCHER_SYSTEM, prompt, max_tokens=512)

        cited_labels = {int(m) for m in _CITATION_MARKER_RE.findall(answer)}
        used_citations = [c for c in all_citations if c.label in cited_labels]
        # If the model (or heuristic) didn't emit recognizable [n] markers,
        # fall back to surfacing all retrieved evidence rather than none --
        # an answer with no visible sources is worse than one that's slightly
        # over-cited.
        citations = used_citations if used_citations else all_citations

        return ResearchFinding(
            subquestion=subquestion,
            answer=answer,
            citations=citations,
            tool_name=self.tool.name,
        )
