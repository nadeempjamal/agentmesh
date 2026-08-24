"""FastAPI application entrypoint.

Run with:  uvicorn app.main:app --reload
Then open: http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.agents.orchestrator import Orchestrator
from app.llm.base import LLMClient
from app.llm.factory import get_llm_client
from app.rag.vector_store import VectorStore, load_documents_from_dir
from app.schemas import HealthResponse, ResearchRequest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = BASE_DIR / "data" / "sample_docs"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="AgentMesh",
    description="A multi-agent research assistant demonstrating orchestration + RAG.",
    version="0.1.0",
)


def _startup_state() -> tuple[LLMClient, VectorStore]:
    """Build the (mock-or-live) LLM client and the in-memory vector store.

    Both are constructed once and shared across requests: the client is
    stateless per call, and the vector store is a read-only index rebuilt
    from `data/sample_docs/` at process start. Factored into a function so
    tests can rebuild fresh state (e.g. pointing at a temp docs directory)
    without importing module-level globals.
    """
    llm = get_llm_client()
    store = load_documents_from_dir(SAMPLE_DOCS_DIR)
    logger.info(
        "AgentMesh ready: llm=%s (live=%s), corpus=%d chunks from %s",
        type(llm).__name__,
        llm.is_live,
        len(store),
        SAMPLE_DOCS_DIR,
    )
    return llm, store


llm_client, vector_store = _startup_state()


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    sources = {c.source for c in vector_store.chunks}
    return HealthResponse(
        status="ok",
        llm_backend=type(llm_client).__name__,
        llm_is_live=llm_client.is_live,
        corpus_documents=len(sources),
        corpus_chunks=len(vector_store),
    )


@app.post("/api/research")
def research(req: ResearchRequest) -> dict:
    """Run the full planner -> researchers -> synthesizer pipeline and
    return the complete trace plus the final cited report as one JSON
    payload. Prefer this endpoint for programmatic / test use; use
    `/api/research/stream` for the step-by-step UI experience.
    """
    orchestrator = Orchestrator(llm_client, vector_store, tool_choice=req.tool)
    try:
        result = orchestrator.run(
            req.question, num_subquestions=req.num_subquestions, top_k=req.top_k
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.to_dict()


@app.post("/api/research/stream")
async def research_stream(req: ResearchRequest) -> StreamingResponse:
    """Same pipeline as `/api/research`, but streamed as newline-delimited
    JSON (one TraceStep per line) as each agent finishes, so the frontend
    can render the planner -> researchers -> synthesizer trace live.
    """
    orchestrator = Orchestrator(llm_client, vector_store, tool_choice=req.tool)

    async def event_stream():
        try:
            async for step in orchestrator.run_stream(
                req.question, num_subquestions=req.num_subquestions, top_k=req.top_k
            ):
                yield json.dumps(step.to_dict()) + "\n"
        except ValueError as exc:
            yield json.dumps({"agent": "error", "title": str(exc), "detail": {}, "elapsed_ms": 0}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


# Serve the static single-page frontend (app/static/index.html + assets).
# Mounted last / at "/" so it acts as a catch-all fallback: the /api/*
# routes registered above are matched first since Starlette tries routes in
# registration order.
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
