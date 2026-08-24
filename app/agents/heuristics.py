"""
Deterministic, dependency-free heuristics used in two places:

1. As the actual reasoning behind `MockLLMClient`'s offline mode.
2. As a fallback the planner/researcher/synthesizer agents fall back to if a
   live LLM's output doesn't parse the way we expect (never crash a
   research run just because a model returned malformed text).

Everything here is plain Python with no I/O, which makes it directly unit
testable without mocking an LLM at all.
"""

from __future__ import annotations

import re

from app.rag.embeddings import tokenize

_LEADING_PHRASES = [
    "what is",
    "what are",
    "what's",
    "how does",
    "how do",
    "how did",
    "why is",
    "why are",
    "why does",
    "explain",
    "describe",
    "tell me about",
    "give an overview of",
    "can you explain",
]

_SUBQUESTION_TEMPLATES = [
    "What is {topic}, and why does it matter?",
    "What are the key components or mechanisms behind {topic}?",
    "What are the main tradeoffs, risks, or challenges associated with {topic}?",
    "What are concrete examples or real-world applications of {topic}?",
    "How does {topic} compare to related alternatives or approaches?",
    "What best practices or recommendations apply to {topic}?",
]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def extract_topic(question: str) -> str:
    """Strip a leading question phrase and trailing punctuation from a question.

    "What is the CAP theorem?" -> "the CAP theorem"
    """
    q = question.strip()
    q = q.rstrip("?").strip()
    lowered = q.lower()
    for phrase in _LEADING_PHRASES:
        if lowered.startswith(phrase):
            q = q[len(phrase) :].strip()
            break
    return q if q else question.strip().rstrip("?").strip()


def decompose_question(question: str, num_subquestions: int = 3) -> list[str]:
    """Deterministically break a research question into sub-questions.

    This is a template-based heuristic, not a semantic decomposition -- it
    always returns the same sub-questions for the same input, which is
    exactly what we want for an offline demo mode and for unit testing.
    """
    if not question or not question.strip():
        raise ValueError("question must be non-empty")
    if num_subquestions <= 0:
        raise ValueError("num_subquestions must be positive")

    topic = extract_topic(question)
    n = min(num_subquestions, len(_SUBQUESTION_TEMPLATES))
    subquestions = [t.format(topic=topic) for t in _SUBQUESTION_TEMPLATES[:n]]
    return subquestions


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = _SENTENCE_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def score_sentence(sentence: str, query_tokens: set[str]) -> float:
    """Jaccard-style overlap between a sentence's tokens and the query's tokens."""
    sentence_tokens = set(tokenize(sentence))
    if not sentence_tokens or not query_tokens:
        return 0.0
    overlap = sentence_tokens & query_tokens
    return len(overlap) / len(sentence_tokens | query_tokens)


def extractive_answer(
    question: str,
    evidence: list[tuple[str, str]],
    max_sentences: int = 3,
) -> tuple[str, list[int]]:
    """Build an extractive, citation-aware answer from evidence.

    `evidence` is a list of (citation_index_1_based, text)-independent pairs
    given as (label, text) where `label` is already the 1-based marker (e.g.
    "1") used to cite it. Returns (answer_text, used_labels) where
    used_labels are the citation numbers actually referenced.
    """
    if not evidence:
        return (
            "No relevant evidence was found in the local corpus for this "
            "sub-question.",
            [],
        )

    query_tokens = set(tokenize(question))
    candidates: list[tuple[float, str, str]] = []  # (score, sentence, label)
    for label, text in evidence:
        for sentence in split_sentences(text):
            score = score_sentence(sentence, query_tokens)
            candidates.append((score, sentence, label))

    if not candidates:
        return (
            "The retrieved evidence did not contain sentences relevant "
            "enough to extract a confident answer.",
            [],
        )

    candidates.sort(key=lambda c: c[0], reverse=True)
    top = [c for c in candidates if c[0] > 0][:max_sentences]
    if not top:
        # Nothing overlapped lexically; fall back to the first sentence of
        # the top-ranked evidence chunk so we still say *something* grounded.
        first_label, first_text = evidence[0]
        first_sentence = (split_sentences(first_text) or [first_text])[0]
        top = [(0.0, first_sentence, first_label)]

    used_labels: list[int] = []
    sentence_parts = []
    for _, sentence, label in top:
        sentence_parts.append(f"{sentence} [{label}]")
        try:
            li = int(label)
            if li not in used_labels:
                used_labels.append(li)
        except ValueError:
            pass

    answer = " ".join(sentence_parts)
    return answer, sorted(used_labels)
