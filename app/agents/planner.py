"""The planner agent: breaks a research question into sub-questions."""

from __future__ import annotations

import re

from app.agents.heuristics import decompose_question
from app.agents.prompts import PLANNER_SYSTEM, build_planner_prompt
from app.llm.base import LLMClient

_NUMBERED_LINE_RE = re.compile(r"^\s*\d+[\.\)]\s*(.+?)\s*$")


def parse_numbered_list(text: str) -> list[str]:
    """Extract items from a numbered list like '1. foo\n2. bar'.

    Tolerant of '1)' vs '1.' and of stray blank lines / preamble text mixed
    in (any non-matching line is simply ignored).
    """
    items = []
    for line in text.splitlines():
        match = _NUMBERED_LINE_RE.match(line)
        if match:
            items.append(match.group(1).strip())
    return items


class PlannerAgent:
    """Decomposes a research question into a small set of sub-questions.

    In live mode, asks the LLM to produce the decomposition and parses its
    numbered-list response. If the response is missing, malformed, or
    yields too few items, falls back to the deterministic heuristic in
    `app.agents.heuristics.decompose_question` so a flaky/creative model
    response never breaks the pipeline.
    """

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def plan(self, question: str, num_subquestions: int = 3) -> list[str]:
        if not question or not question.strip():
            raise ValueError("question must be non-empty")
        if num_subquestions <= 0:
            raise ValueError("num_subquestions must be positive")

        prompt = build_planner_prompt(question, num_subquestions)
        raw = self.llm.complete(PLANNER_SYSTEM, prompt, max_tokens=512)
        subquestions = parse_numbered_list(raw)

        if len(subquestions) < 1:
            subquestions = decompose_question(question, num_subquestions=num_subquestions)
        elif len(subquestions) > num_subquestions:
            subquestions = subquestions[:num_subquestions]

        # De-duplicate while preserving order, in case a model repeats itself.
        seen: set[str] = set()
        deduped = []
        for sq in subquestions:
            key = sq.lower().strip()
            if key not in seen:
                seen.add(key)
                deduped.append(sq)
        return deduped
