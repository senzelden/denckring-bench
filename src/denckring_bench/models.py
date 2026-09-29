"""Model clients: send one prompt, get one recorded completion.

No sampling knobs beyond `max_tokens` and `effort`: the default model rejects non-default
temperature/top_p. No refusal `fallbacks` either: a fallback would silently swap the model being
measured, so a refusal is recorded as a refusal.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Literal, Protocol

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from pydantic import BaseModel, ConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Completion(BaseModel):
    """One model response as stored in a per-instance record."""

    model_config = ConfigDict(frozen=True)

    text: str
    stop_reason: str | None
    refusal_category: str | None
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str


class SamplingParams(BaseModel):
    """Request parameters recorded in the manifest. `effort=None` means the API default."""

    model_config = ConfigDict(frozen=True)

    max_tokens: int = 16000
    effort: Effort | None = None


class Model(Protocol):
    id: str

    def complete(self, prompt: str, *, params: SamplingParams) -> Completion: ...


class AnthropicModel:
    def __init__(
        self, model_id: str = "claude-sonnet-5-5", client: anthropic.Anthropic | None = None
    ) -> None:
        self.id = model_id
        self._client = client if client is not None else anthropic.Anthropic()

    def complete(self, prompt: str, *, params: SamplingParams) -> Completion:
        request: MessageCreateParamsNonStreaming = {
            "model": self.id,
            "max_tokens": params.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if params.effort is not None:
            request["output_config"] = {"effort": params.effort}
        start = time.perf_counter()
        response = self._client.messages.create(**request)
        latency = time.perf_counter() - start
        category: str | None = None
        if response.stop_reason == "refusal" and response.stop_details is not None:
            category = response.stop_details.category
        return Completion(
            text="".join(b.text for b in response.content if b.type == "text"),
            stop_reason=response.stop_reason,
            refusal_category=category,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_s=latency,
            model=response.model,
        )


class FakeModel:
    """Deterministic offline model for tests. A mapping miss raises KeyError."""

    def __init__(self, responses: Callable[[str], str] | Mapping[str, str], id: str = "fake"):
        self.id = id
        self._responses = responses

    def complete(self, prompt: str, *, params: SamplingParams) -> Completion:
        text = self._responses(prompt) if callable(self._responses) else self._responses[prompt]
        return Completion(
            text=text,
            stop_reason="end_turn",
            refusal_category=None,
            input_tokens=0,
            output_tokens=0,
            latency_s=0.0,
            model=self.id,
        )
