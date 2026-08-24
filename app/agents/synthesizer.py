"""The synthesizer agent: combines researcher findings into one final report."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.agents.prompts import SYNTHESIZER_SYSTEM, build_synthesizer_prompt
from app.agents.researcher import Citation, ResearchFinding
from app.llm.base import LLMClient

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")


@dataclass
class FinalReport:
    question: str
    report_markdown: str
    citations: list[Citation] = field(default_factory=list)


def _renumber_finding(finding: ResearchFinding, start: int) -> tuple[str, list[Citation], int]:
    """Rewrite a finding's local [n] citation markers into globally unique
    numbers (each researcher agent numbers its own evidence starting at 1,
    so naively concatenating findings would produce colliding citation
    numbers across sub-questions).

    Returns (rewritten_answer_text, global_citations_for_this_finding, next_start).
    """
    mapping: dict[int, int] = {}
    global_citations: list[Citation] = []
    next_num = start
    for c in finding.citations:
        mapping[c.label] = next_num
        global_citations.append(
            Citation(label=next_num, source=c.source, snippet=c.snippet, score=c.score)
        )
        next_num += 1

    def repl(match: re.Match[str]) -> str:
        local = int(match.group(1))
        return f"[{mapping.get(local, local)}]"

    rewritten = _CITATION_MARKER_RE.sub(repl, finding.answer)
    return rewritten, global_citations, next_num


class SynthesizerAgent:
    """Merges per-sub-question findings into one coherent, cited report."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def synthesize(self, question: str, findings: list[ResearchFinding]) -> FinalReport:
        if not question or not question.strip():
            raise ValueError("question must be non-empty")

        all_citations: list[Citation] = []
        sub_results: list[tuple[str, str]] = []
        next_num = 1
        for finding in findings:
            rewritten_answer, global_citations, next_num = _renumber_finding(finding, next_num)
            all_citations.extend(global_citations)
            sub_results.append((finding.subquestion, rewritten_answer))

        prompt = build_synthesizer_prompt(question, sub_results)
        report_markdown = self.llm.complete(SYNTHESIZER_SYSTEM, prompt, max_tokens=2048)

        return FinalReport(
            question=question,
            report_markdown=report_markdown,
            citations=all_citations,
        )
