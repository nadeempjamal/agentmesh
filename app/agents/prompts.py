"""Structured prompt builders shared by every agent.

Prompts use a lightweight `KEY: value` / block format rather than free-form
prose. Two reasons:

1. It gives `MockLLMClient` something reliable to parse for its offline
   heuristics (see app/llm/mock_client.py).
2. Claude (and most instruction-tuned LLMs) follow explicitly labeled
   sections at least as well as prose, so live mode loses nothing.
"""

from __future__ import annotations

PLANNER_SYSTEM = (
    "You are the planning agent in a multi-agent research assistant. Given a "
    "user's research question, break it into a small number of focused, "
    "non-overlapping sub-questions that together cover the topic well. "
    "Reply with ONLY a numbered list, one sub-question per line, no preamble."
)

RESEARCHER_SYSTEM = (
    "You are a researcher agent. You are given one sub-question and a list "
    "of numbered evidence snippets retrieved from a knowledge base. Write a "
    "concise, well-grounded answer using ONLY the evidence provided. Cite "
    "evidence inline using its bracketed number, e.g. [1], [2]. If the "
    "evidence does not support a confident answer, say so plainly rather "
    "than guessing."
)

SYNTHESIZER_SYSTEM = (
    "You are the synthesizer agent. You are given the original research "
    "question and a set of sub-answers, each already grounded in cited "
    "evidence. Combine them into one well-organized markdown report that "
    "directly answers the original question: a short introduction, a few "
    "thematic sections (not necessarily one per sub-question), and a brief "
    "conclusion. Preserve the existing citation markers like [1], [2] "
    "verbatim -- do not renumber or invent new ones."
)


def build_planner_prompt(question: str, num_subquestions: int) -> str:
    return (
        f"TASK: decompose\n"
        f"QUESTION: {question}\n"
        f"NUM_SUBQUESTIONS: {num_subquestions}\n"
    )


def build_researcher_prompt(subquestion: str, evidence: list[tuple[str, str, str]]) -> str:
    """`evidence` is a list of (label, source, text) triples, 1-based labels."""
    lines = [f"TASK: answer_with_citations", f"SUBQUESTION: {subquestion}", "EVIDENCE:"]
    for label, source, text in evidence:
        flat_text = " ".join(text.split())
        lines.append(f"[{label}] (source: {source}) {flat_text}")
    lines.append(
        "INSTRUCTIONS: Using ONLY the evidence above, write a concise, "
        "well-cited answer to the subquestion. Cite sources inline like "
        "[1], [2]. If the evidence is insufficient, say so plainly."
    )
    return "\n".join(lines)


def build_synthesizer_prompt(question: str, sub_results: list[tuple[str, str]]) -> str:
    """`sub_results` is a list of (subquestion, answer_text) pairs, in order."""
    lines = [f"TASK: synthesize", f"ORIGINAL_QUESTION: {question}", "SUB_ANSWERS:"]
    for i, (subq, answer) in enumerate(sub_results, start=1):
        lines.append(f"[{i}] Subquestion: {subq}")
        lines.append(f"    Answer: {answer}")
    lines.append(
        "INSTRUCTIONS: Combine the sub-answers above into a single "
        "well-organized markdown report that directly answers the original "
        "question. Preserve citation markers like [1], [2] verbatim."
    )
    return "\n".join(lines)
