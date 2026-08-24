"""Pydantic request/response models for the public API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The research question to investigate.",
        examples=["What are the main tradeoffs between consistency and availability in distributed systems?"],
    )
    num_subquestions: int = Field(
        default=3, ge=1, le=6, description="How many sub-questions the planner should produce."
    )
    top_k: int = Field(
        default=4, ge=1, le=10, description="How many evidence chunks each researcher retrieves."
    )
    tool: Literal["local_docs", "web_stub"] = Field(
        default="local_docs",
        description="Which research tool to use: local RAG retrieval, or the web-search stub.",
    )


class HealthResponse(BaseModel):
    status: str
    llm_backend: str
    llm_is_live: bool
    corpus_documents: int
    corpus_chunks: int
