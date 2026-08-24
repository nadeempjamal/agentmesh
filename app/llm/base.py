"""The LLM abstraction every agent talks to.

Every agent (planner, researcher, synthesizer) depends only on this
`LLMClient` protocol, never on a concrete provider. That keeps the
orchestration logic testable with a deterministic mock, and means adding a
new provider (OpenAI, a local model via Ollama, etc.) is just a new class
implementing `complete()`.
"""

from __future__ import annotations

from typing import Protocol


class LLMClient(Protocol):
    """Minimal interface: take a system prompt + user prompt, return text."""

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        """Return a completion for `prompt`, steered by `system`.

        Implementations should be synchronous and side-effect free beyond the
        underlying API/heuristic call itself.
        """
        ...

    @property
    def is_live(self) -> bool:
        """True if this client calls a real hosted model, False if it's a
        local/offline heuristic. Surfaced in API responses so callers (and
        the demo UI) can show whether a run used a real LLM or the offline
        fallback.
        """
        ...
