"""Picks the right LLMClient implementation based on environment config.

This is the single place that decides "live vs. mock" so the rest of the
app (agents, API routes) never has to branch on whether an API key is
present -- they just get an `LLMClient` and call `.complete(...)`.
"""

from __future__ import annotations

import logging
import os

from app.llm.base import LLMClient
from app.llm.mock_client import MockLLMClient

logger = logging.getLogger(__name__)


def get_llm_client() -> LLMClient:
    """Return an AnthropicClient if ANTHROPIC_API_KEY is set and usable,
    otherwise fall back to the deterministic MockLLMClient.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return MockLLMClient()

    try:
        from app.llm.anthropic_client import AnthropicClient

        return AnthropicClient(api_key=api_key)
    except Exception:
        logger.exception(
            "ANTHROPIC_API_KEY was set but AnthropicClient could not be "
            "constructed; falling back to MockLLMClient."
        )
        return MockLLMClient()
