"""
Orchestrates the full planner -> researchers -> synthesizer pipeline and
produces a step-by-step trace, which is what powers the "watch the agents
think" UI.

This module is the one place that wires the three agents and a research
tool together; everything else (FastAPI routes, tests) talks to
`Orchestrator`, not to the individual agents directly.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import AsyncIterator, Literal

from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearcherAgent, ResearchFinding
from app.agents.synthesizer import FinalReport, SynthesizerAgent
from app.llm.base import LLMClient
from app.rag.tools import DocumentRetrievalTool, ResearchTool, WebSearchStubTool
from app.rag.vector_store import VectorStore

ToolChoice = Literal["local_docs", "web_stub"]


@dataclass
class TraceStep:
    """One entry in the agent trace, in the order it happened."""

    agent: str  # "planner" | "researcher" | "synthesizer"
    title: str
    detail: dict
    elapsed_ms: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ResearchRunResult:
    question: str
    trace: list[TraceStep]
    findings: list[ResearchFinding]
    report: FinalReport
    llm_is_live: bool
    tool_name: str

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "llm_is_live": self.llm_is_live,
            "tool_name": self.tool_name,
            "trace": [s.to_dict() for s in self.trace],
            "report": {
                "markdown": self.report.report_markdown,
                "citations": [asdict(c) for c in self.report.citations],
            },
        }


def _build_tool(tool_choice: ToolChoice, vector_store: VectorStore) -> ResearchTool:
    if tool_choice == "web_stub":
        return WebSearchStubTool()
    return DocumentRetrievalTool(vector_store)


class Orchestrator:
    """Coordinates PlannerAgent -> N x ResearcherAgent -> SynthesizerAgent."""

    def __init__(
        self,
        llm: LLMClient,
        vector_store: VectorStore,
        tool_choice: ToolChoice = "local_docs",
    ) -> None:
        self.llm = llm
        self.vector_store = vector_store
        self.tool = _build_tool(tool_choice, vector_store)
        self.planner = PlannerAgent(llm)
        self.researcher = ResearcherAgent(llm, self.tool)
        self.synthesizer = SynthesizerAgent(llm)

    def run(self, question: str, num_subquestions: int = 3, top_k: int = 4) -> ResearchRunResult:
        """Run the full pipeline synchronously and return the complete result."""
        trace: list[TraceStep] = []

        t0 = time.perf_counter()
        subquestions = self.planner.plan(question, num_subquestions=num_subquestions)
        trace.append(
            TraceStep(
                agent="planner",
                title=f"Decomposed question into {len(subquestions)} sub-questions",
                detail={"subquestions": subquestions},
                elapsed_ms=_elapsed_ms(t0),
            )
        )

        findings: list[ResearchFinding] = []
        for i, sq in enumerate(subquestions, start=1):
            t1 = time.perf_counter()
            finding = self.researcher.investigate(sq, top_k=top_k)
            findings.append(finding)
            trace.append(
                TraceStep(
                    agent="researcher",
                    title=f"Researcher {i}/{len(subquestions)} investigated: {sq}",
                    detail={
                        "subquestion": finding.subquestion,
                        "answer": finding.answer,
                        "tool_name": finding.tool_name,
                        "num_citations": len(finding.citations),
                        "citations": [asdict(c) for c in finding.citations],
                    },
                    elapsed_ms=_elapsed_ms(t1),
                )
            )

        t2 = time.perf_counter()
        report = self.synthesizer.synthesize(question, findings)
        trace.append(
            TraceStep(
                agent="synthesizer",
                title="Synthesized final report from all sub-answers",
                detail={
                    "num_citations": len(report.citations),
                },
                elapsed_ms=_elapsed_ms(t2),
            )
        )

        return ResearchRunResult(
            question=question,
            trace=trace,
            findings=findings,
            report=report,
            llm_is_live=self.llm.is_live,
            tool_name=self.tool.name,
        )

    async def run_stream(
        self, question: str, num_subquestions: int = 3, top_k: int = 4
    ) -> AsyncIterator[TraceStep]:
        """Same pipeline as `run`, but yields each TraceStep as it completes
        so the API can stream it to the frontend (NDJSON) for a step-by-step
        "watch the agents work" view. Agent calls themselves are synchronous
        (the mock heuristics and the Anthropic SDK's default client are both
        blocking), so this is cooperative-yielding, not true concurrency --
        good enough for a demo UI, and a clean seam if you later want to
        run researchers concurrently with asyncio.gather / a thread pool.
        """
        t0 = time.perf_counter()
        subquestions = self.planner.plan(question, num_subquestions=num_subquestions)
        planner_step = TraceStep(
            agent="planner",
            title=f"Decomposed question into {len(subquestions)} sub-questions",
            detail={"subquestions": subquestions},
            elapsed_ms=_elapsed_ms(t0),
        )
        yield planner_step

        findings: list[ResearchFinding] = []
        for i, sq in enumerate(subquestions, start=1):
            t1 = time.perf_counter()
            finding = self.researcher.investigate(sq, top_k=top_k)
            findings.append(finding)
            yield TraceStep(
                agent="researcher",
                title=f"Researcher {i}/{len(subquestions)} investigated: {sq}",
                detail={
                    "subquestion": finding.subquestion,
                    "answer": finding.answer,
                    "tool_name": finding.tool_name,
                    "num_citations": len(finding.citations),
                    "citations": [asdict(c) for c in finding.citations],
                },
                elapsed_ms=_elapsed_ms(t1),
            )

        t2 = time.perf_counter()
        report = self.synthesizer.synthesize(question, findings)
        yield TraceStep(
            agent="synthesizer",
            title="Synthesized final report from all sub-answers",
            detail={
                "markdown": report.report_markdown,
                "citations": [asdict(c) for c in report.citations],
            },
            elapsed_ms=_elapsed_ms(t2),
        )


def _elapsed_ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)
