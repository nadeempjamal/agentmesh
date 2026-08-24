"""Real LLM backend: calls the Anthropic Messages API.

Only imported/instantiated when `ANTHROPIC_API_KEY` is set (see
`app/llm/factory.py`); the rest of the app never imports the `anthropic`
package directly, so `MockLLMClient`-only usage never even needs it
installed at runtime (it's still listed in requirements.txt for when you do
want live mode).
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-4-5-20250929"


class AnthropicClient:
    """Thin wrapper around `anthropic.Anthropic().messages.create(...)`."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "AnthropicClient requires ANTHROPIC_API_KEY to be set. "
                "Use app.llm.factory.get_llm_client() to get a MockLLMClient "
                "fallback automatically when no key is present."
            )
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - defensive
            raise ImportError(
                "The 'anthropic' package is required for AnthropicClient. "
                "It is included in requirements.txt."
            ) from exc

        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)

    @property
    def is_live(self) -> bool:
        return True

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception:
            logger.exception("AnthropicClient.complete failed; caller should handle fallback")
            raise

        parts = []
        for block in response.content:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "".join(parts).strip()
