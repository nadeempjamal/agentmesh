"""API endpoint tests using FastAPI's TestClient.

`conftest.py` strips ANTHROPIC_API_KEY before this module (or anything
else) imports `app.main`, so these tests always exercise the deterministic
offline MockLLMClient path -- no network calls, no API key required.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint_reports_offline_mode_and_corpus_stats():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["llm_is_live"] is False
    assert data["llm_backend"] == "MockLLMClient"
    assert data["corpus_documents"] >= 5
    assert data["corpus_chunks"] > 0


def test_research_endpoint_returns_full_trace_and_report():
    payload = {
        "question": "What are the tradeoffs between consistency and availability?",
        "num_subquestions": 2,
        "top_k": 3,
        "tool": "local_docs",
    }
    res = client.post("/api/research", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["question"] == payload["question"]
    assert data["llm_is_live"] is False
    assert data["tool_name"] == "document_retrieval"

    # trace should contain: 1 planner step, N researcher steps, 1 synthesizer step
    agents = [step["agent"] for step in data["trace"]]
    assert agents[0] == "planner"
    assert agents[-1] == "synthesizer"
    assert agents.count("researcher") == payload["num_subquestions"]

    planner_step = data["trace"][0]
    assert len(planner_step["detail"]["subquestions"]) == payload["num_subquestions"]

    assert "markdown" in data["report"]
    assert data["report"]["markdown"]
    assert isinstance(data["report"]["citations"], list)
    assert len(data["report"]["citations"]) > 0
    for citation in data["report"]["citations"]:
        assert set(citation.keys()) >= {"label", "source", "snippet", "score"}


def test_research_endpoint_with_web_stub_tool():
    payload = {
        "question": "What is the latest news about a fictional topic?",
        "num_subquestions": 1,
        "top_k": 1,
        "tool": "web_stub",
    }
    res = client.post("/api/research", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["tool_name"] == "web_search_stub"


def test_research_endpoint_rejects_too_short_question():
    res = client.post("/api/research", json={"question": "hi"})
    assert res.status_code == 422


def test_research_endpoint_rejects_missing_question():
    res = client.post("/api/research", json={})
    assert res.status_code == 422


def test_research_endpoint_rejects_invalid_tool_choice():
    res = client.post(
        "/api/research", json={"question": "What is sharding used for?", "tool": "not_a_real_tool"}
    )
    assert res.status_code == 422


def test_research_stream_endpoint_yields_ndjson_trace_lines():
    payload = {
        "question": "How do consensus algorithms achieve fault tolerance?",
        "num_subquestions": 2,
        "top_k": 2,
        "tool": "local_docs",
    }
    with client.stream("POST", "/api/research/stream", json=payload) as res:
        assert res.status_code == 200
        lines = [line for line in res.iter_lines() if line.strip()]

    assert len(lines) == 1 + payload["num_subquestions"] + 1  # planner + researchers + synthesizer
    steps = [json.loads(line) for line in lines]
    assert steps[0]["agent"] == "planner"
    assert steps[-1]["agent"] == "synthesizer"
    assert "markdown" in steps[-1]["detail"]


def test_static_frontend_is_served_at_root():
    res = client.get("/")
    assert res.status_code == 200
    assert "AgentMesh" in res.text
