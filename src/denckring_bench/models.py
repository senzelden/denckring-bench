"""Model clients: send a prompt, alone or after earlier turns, get one recorded completion.

Every Anthropic request is streamed and read back through the SDK's `get_final_message()`
(ruling R53): a non-streaming request with a large `max_tokens` is refused client-side by the
SDK, and streaming keeps the connection alive for as long as the answer takes. The final message
is the same `Message` the non-streaming call returns, so everything recorded from it is too.

No sampling knobs beyond `max_tokens` and `effort`: the default model rejects non-default
temperature/top_p. No refusal `fallbacks` either: a fallback would silently swap the model being
measured, so a refusal is recorded as a refusal.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

import anthropic
import httpx2
from anthropic.lib.streaming import MessageStreamManager
from anthropic.types import ContentBlock, Message, MessageParam
from pydantic import BaseModel, ConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]

#: SDK retries per request for the default client (ruling R56): the SDK's default of 2, with
#: backoff up to 8 s, turns an overload burst of more than about ten seconds into recorded
#: errors across a run of hundreds of calls.
MAX_RETRIES = 6


class ModelCallError(Exception):
    """A model call failed in transport or at the provider, not in this repository's code.

    The run loop records it per instance (ruling R22, narrowed by R54), as it does the
    `anthropic` SDK's own API errors. Test doubles raise it to simulate a failed call;
    `AnthropicModel` raises it only for a transport error while reading a stream, which the SDK
    does not wrap in its own error hierarchy.
    """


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


@dataclass(frozen=True)
class Turn:
    """One exchange of a conversation: the user prompt and the model's answer to it.

    `replay` is the answer as the provider returned it, which a later request must send back
    unmodified (for Anthropic, every content block, thinking included; ruling R32). It is opaque
    to the bench, lives only for the run, and is never written to the result JSON.
    """

    prompt: str
    completion: Completion
    replay: object = None


class Model(Protocol):
    id: str

    def complete(self, prompt: str, *, params: SamplingParams) -> Completion: ...

    def converse(self, history: Sequence[Turn], prompt: str, *, params: SamplingParams) -> Turn:
        """Answer `prompt` as the next user turn after `history`, which this model produced."""
        ...


class AnthropicModel:
    def __init__(
        self, model_id: str = "claude-sonnet-5-5", client: anthropic.Anthropic | None = None
    ) -> None:
        self.id = model_id
        self._client = (
            client if client is not None else anthropic.Anthropic(max_retries=MAX_RETRIES)
        )

    def complete(self, prompt: str, *, params: SamplingParams) -> Completion:
        return self.converse((), prompt, params=params).completion

    def converse(self, history: Sequence[Turn], prompt: str, *, params: SamplingParams) -> Turn:
        # The API is stateless: every request carries the whole conversation. Each earlier
        # answer goes back as the exact `response.content` list the SDK returned (thinking
        # blocks and their signatures untouched), never rebuilt from its text, and the history
        # is append-only, so no earlier thinking block is invalidated (ruling R32).
        messages: list[MessageParam] = []
        for turn in history:
            messages.append({"role": "user", "content": turn.prompt})
            messages.append({"role": "assistant", "content": _replay(turn)})
        messages.append({"role": "user", "content": prompt})
        start = time.perf_counter()
        response = self._send(messages, params)
        latency = time.perf_counter() - start
        category: str | None = None
        if response.stop_reason == "refusal" and response.stop_details is not None:
            category = response.stop_details.category
        completion = Completion(
            text="".join(b.text for b in response.content if b.type == "text"),
            stop_reason=response.stop_reason,
            refusal_category=category,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_s=latency,
            model=response.model,
        )
        return Turn(prompt=prompt, completion=completion, replay=response.content)

    def _send(self, messages: list[MessageParam], params: SamplingParams) -> Message:
        """The one place a request leaves the process (the test suite guards it).

        Streams the request and returns the SDK's accumulated final message (ruling R53).
        """
        try:
            with self._stream(messages, params) as stream:
                message = stream.get_final_message()
        except (httpx2.TransportError, httpx2.DecodingError) as exc:
            # A connection lost mid-stream, or a body whose content-encoding breaks off,
            # surfaces from the body iterator unwrapped (R55); the SDK wraps (and retries) only
            # the errors of opening the request.
            raise ModelCallError(f"{type(exc).__name__} while streaming: {exc}") from exc
        if message.stop_reason is None:
            # The API always sends one in `message_delta`. Without it the body ended early but
            # cleanly, and the snapshot is a partial answer with placeholder usage, which the
            # non-streaming path could never return.
            raise ModelCallError("stream ended before message_delta (no stop_reason)")
        return message

    def _stream(self, messages: list[MessageParam], params: SamplingParams) -> MessageStreamManager:
        if params.effort is None:
            return self._client.messages.stream(
                model=self.id, max_tokens=params.max_tokens, messages=messages
            )
        return self._client.messages.stream(
            model=self.id,
            max_tokens=params.max_tokens,
            messages=messages,
            output_config={"effort": params.effort},
        )


def _replay(turn: Turn) -> list[ContentBlock]:
    """An earlier answer's content blocks, exactly as the SDK returned them."""
    if not isinstance(turn.replay, list):
        raise ValueError(
            "an earlier turn has no Anthropic content to replay; "
            "a conversation must be continued by the model that produced it"
        )
    return cast(list[ContentBlock], turn.replay)


class FakeModel:
    """Deterministic offline model for tests. A mapping miss raises KeyError.

    In a conversation the answer depends on the latest prompt only; the history is ignored.
    """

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

    def converse(self, history: Sequence[Turn], prompt: str, *, params: SamplingParams) -> Turn:
        return Turn(prompt=prompt, completion=self.complete(prompt, params=params))
