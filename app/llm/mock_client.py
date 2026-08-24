"""
An offline, deterministic LLM stand-in.

`MockLLMClient` implements the exact same `LLMClient` protocol as
`AnthropicClient`, so every agent works identically whether or not an API
key is configured -- the only difference is answer quality. It parses the
lightweight, structured prompt format the agents send (see
`app/agents/prompts.py`) and answers using plain extractive/template
heuristics from `app/agents/heuristics.py`: no network calls, no randomness,
same input always produces the same output.

This is what makes `pip install -r requirements.txt && uvicorn app.main:app`
work immediately for anyone who clones the repo with no ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import re

from app.agents.heuristics import decompose_question, extractive_answer

_FIELD_RE_TEMPLATE = r"^{name}:\s*(.*)$"
_EVIDENCE_LINE_RE = re.compile(r"^\[(\d+)\]\s*\(source:\s*([^)]+)\)\s*(.*)$")
_SUBANSWER_HEADER_RE = re.compile(r"^\[(\d+)\]\s*Subquestion:\s*(.*)$")
_SUBANSWER_BODY_RE = re.compile(r"^\s*Answer:\s*(.*)$")


def _field(prompt: str, name: str) -> str:
    match = re.search(_FIELD_RE_TEMPLATE.format(name=re.escape(name)), prompt, re.MULTILINE)
    return match.group(1).strip() if match else ""


class MockLLMClient:
    """Deterministic, offline heuristic client. No API key required."""

    def __init__(self) -> None:
        pass

    @property
    def is_live(self) -> bool:
        return False

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        task = _field(prompt, "TASK")
        if task == "decompose":
            return self._decompose(prompt)
        if task == "answer_with_citations":
            return self._answer_with_citations(prompt)
        if task == "synthesize":
            return self._synthesize(prompt)
        return self._generic_fallback(prompt)

    # -- task handlers ---------------------------------------------------

    def _decompose(self, prompt: str) -> str:
        question = _field(prompt, "QUESTION")
        n_raw = _field(prompt, "NUM_SUBQUESTIONS")
        try:
            n = int(n_raw)
        except ValueError:
            n = 3
        subquestions = decompose_question(question, num_subquestions=n)
        return "\n".join(f"{i + 1}. {q}" for i, q in enumerate(subquestions))

    def _answer_with_citations(self, prompt: str) -> str:
        subquestion = _field(prompt, "SUBQUESTION")
        evidence: list[tuple[str, str]] = []
        in_evidence = False
        for line in prompt.splitlines():
            if line.strip() == "EVIDENCE:":
                in_evidence = True
                continue
            if in_evidence:
                if line.strip().startswith("INSTRUCTIONS:"):
                    break
                m = _EVIDENCE_LINE_RE.match(line.strip())
                if m:
                    label, _source, text = m.groups()
                    evidence.append((label, text))
        answer, _used = extractive_answer(subquestion, evidence)
        return answer

    def _synthesize(self, prompt: str) -> str:
        question = _field(prompt, "ORIGINAL_QUESTION")
        pairs: list[tuple[str, str]] = []
        current_subq: str | None = None
        current_idx: str | None = None
        for line in prompt.splitlines():
            header = _SUBANSWER_HEADER_RE.match(line.strip())
            if header:
                current_idx, current_subq = header.groups()
                continue
            body = _SUBANSWER_BODY_RE.match(line)
            if body and current_subq is not None:
                pairs.append((current_subq, body.group(1)))
                current_subq = None

        lines = [f"## Research Report: {question}", ""]
        lines.append(
            "*This report was assembled by AgentMesh's offline synthesizer "
            "(no live LLM configured), by combining the researcher agents' "
            "extractive sub-answers below.*"
        )
        lines.append("")
        for i, (subq, answer) in enumerate(pairs, start=1):
            lines.append(f"### {i}. {subq}")
            lines.append("")
            lines.append(answer)
            lines.append("")
        lines.append("### Summary")
        lines.append("")
        if pairs:
            lines.append(
                f"Across the {len(pairs)} sub-questions investigated above, the "
                f"evidence gathered from the local knowledge base provides a "
                f"grounded, citation-backed starting point for understanding "
                f'"{question}". See the numbered citations for direct links back '
                f"to source chunks."
            )
        else:
            lines.append(
                "No sub-answers were available to synthesize. This usually means "
                "retrieval found no relevant documents for this question."
            )
        return "\n".join(lines)

    def _generic_fallback(self, prompt: str) -> str:
        return (
            "MockLLMClient received an unrecognized task format and could not "
            "produce a structured heuristic response. Prompt was: "
            f"{prompt[:200]}"
        )
