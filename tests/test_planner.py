"""Tests for the planner agent's question-decomposition logic."""

from __future__ import annotations

import pytest

from app.agents.heuristics import decompose_question, extract_topic
from app.agents.planner import PlannerAgent, parse_numbered_list
from app.llm.mock_client import MockLLMClient


# --- pure heuristic functions --------------------------------------------


def test_extract_topic_strips_leading_question_phrase():
    assert extract_topic("What is the CAP theorem?") == "the CAP theorem"
    assert extract_topic("How does Raft work?") == "Raft work"
    assert extract_topic("Explain sharding") == "sharding"


def test_extract_topic_falls_back_to_stripped_question_when_no_lead_phrase():
    assert extract_topic("Sharding strategies") == "Sharding strategies"


def test_decompose_question_returns_requested_count():
    subqs = decompose_question("What is distributed consensus?", num_subquestions=3)
    assert len(subqs) == 3
    assert all(isinstance(q, str) and q.strip() for q in subqs)


def test_decompose_question_is_deterministic():
    a = decompose_question("How should I design a caching layer?", num_subquestions=4)
    b = decompose_question("How should I design a caching layer?", num_subquestions=4)
    assert a == b


def test_decompose_question_subquestions_are_unique():
    subqs = decompose_question("What is sharding?", num_subquestions=5)
    assert len(subqs) == len(set(subqs))


def test_decompose_question_embeds_topic_in_each_subquestion():
    subqs = decompose_question("What is the CAP theorem?", num_subquestions=3)
    for q in subqs:
        assert "CAP theorem" in q


def test_decompose_question_rejects_empty_question():
    with pytest.raises(ValueError):
        decompose_question("", num_subquestions=3)
    with pytest.raises(ValueError):
        decompose_question("   ", num_subquestions=3)


def test_decompose_question_rejects_nonpositive_count():
    with pytest.raises(ValueError):
        decompose_question("What is caching?", num_subquestions=0)
    with pytest.raises(ValueError):
        decompose_question("What is caching?", num_subquestions=-1)


def test_decompose_question_caps_at_available_templates():
    # Requesting more sub-questions than the heuristic has templates for
    # should not raise -- it should just return as many distinct ones as it has.
    subqs = decompose_question("What is load balancing?", num_subquestions=50)
    assert 1 <= len(subqs) <= 50
    assert len(subqs) == len(set(subqs))


# --- parse_numbered_list ---------------------------------------------------


def test_parse_numbered_list_extracts_items():
    text = "1. First item\n2. Second item\n3. Third item"
    assert parse_numbered_list(text) == ["First item", "Second item", "Third item"]


def test_parse_numbered_list_tolerates_parens_and_blank_lines():
    text = "1) First\n\n2) Second\n"
    assert parse_numbered_list(text) == ["First", "Second"]


def test_parse_numbered_list_ignores_non_numbered_preamble():
    text = "Here are the sub-questions:\n1. Alpha\n2. Beta"
    assert parse_numbered_list(text) == ["Alpha", "Beta"]


def test_parse_numbered_list_returns_empty_for_unstructured_text():
    assert parse_numbered_list("just some prose with no list at all") == []


# --- PlannerAgent (end-to-end with MockLLMClient) --------------------------


def test_planner_agent_produces_requested_number_of_subquestions(mock_llm):
    planner = PlannerAgent(mock_llm)
    subqs = planner.plan("What is the CAP theorem?", num_subquestions=4)
    assert len(subqs) == 4


def test_planner_agent_rejects_empty_question(mock_llm):
    planner = PlannerAgent(mock_llm)
    with pytest.raises(ValueError):
        planner.plan("", num_subquestions=3)


def test_planner_agent_rejects_nonpositive_num_subquestions(mock_llm):
    planner = PlannerAgent(mock_llm)
    with pytest.raises(ValueError):
        planner.plan("What is caching?", num_subquestions=0)


def test_planner_agent_falls_back_to_heuristic_on_malformed_llm_output():
    class GarbageLLM(MockLLMClient):
        def complete(self, system, prompt, max_tokens=1024):
            return "I cannot help with that."

    planner = PlannerAgent(GarbageLLM())
    subqs = planner.plan("What is sharding?", num_subquestions=3)
    assert len(subqs) == 3
