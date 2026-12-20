"""Mistral models through the chat completions API (spec D15, R174).

`POST /v1/chat/completions`, streamed: each server-sent event is one chunk, and the stream ends
with `data: [DONE]`, so it ended normally only if a chunk carried a `finish_reason` and the
sentinel came. A delta's `content` is a string or a list of chunks: `thinking` chunks are
thinking, `text` chunks and strings the answer. The API keeps nothing: every request carries the
whole conversation, each earlier answer as the assistant message with its thinking chunks. The
run's seed is sent as `random_seed`, reduced to the 32-bit integer the API takes
(`api.int32_seed`).
"""

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from denckring_bench.api import (
    MAX_RETRIES,
    ApiClient,
    ServerEvent,
    Unreadable,
    as_count,
    as_dict,
    as_dicts,
    int32_seed,
    require_key,
)
from denckring_bench.models import (
    SERVER_STOP,
    Backend,
    Completion,
    ModelCallError,
    ModelSetupError,
    SamplingParams,
    Turn,
)
from denckring_bench.reasoning import DEFAULT, Level

BASE_URL = "https://api.mistral.ai"
KEY_VARIABLE = "MISTRAL_API_KEY"
KEY_ENTRY = "api/mistral"
PATH = "/v1/chat/completions"
DONE = "[DONE]"

#: The bench's level as `reasoning_effort` (R174): `off` is `none`. A level the model does not
#: take is refused by the API (a 400, so a `ModelSetupError`, R170), never replaced.
EFFORT: dict[Level, str] = {"off": "none", "low": "low", "medium": "medium", "high": "high"}

#: `finish_reason` as the bench's stop reason; another reason (`tool_calls`) is a
#: `ModelCallError`. Mistral documents no refusal stop: until one is seen there is none (R174).
#: `error` is the server giving up on the answer: the same request is sent again, with backoff,
#: up to `MAX_RETRIES` times, and past them it is a labelled server stop (R214).
FINISH_ERROR = "error"
_STOPS: dict[str, str] = {"stop": "end_turn", "length": "max_tokens", "model_length": "max_tokens"}


@dataclass(frozen=True)
class _MistralReplay:
    """An earlier answer as a later request's assistant `content`: its chunks merged (thinking
    first, as streamed) when it thought, else its text."""

    content: str | list[dict[str, Any]]


def text_replay(text: str) -> _MistralReplay:
    """An answer replayed as its text alone (a saved first answer, or a placeholder, R125)."""
    return _MistralReplay(text)


def _replay(turn: Turn) -> _MistralReplay:
    if not isinstance(turn.replay, _MistralReplay):
        raise ValueError(
            "an earlier turn has no Mistral content to replay; "
            "a conversation must be continued by the model that produced it"
        )
    return turn.replay


def _text(chunk: dict[str, Any], where: str) -> str:
    text = chunk.get("text")
    if not isinstance(text, str):
        raise Unreadable(f"{where} text is not a string")
    return text


def _append_text(chunks: list[dict[str, Any]], text: str) -> None:
    """`text` appended to `chunks`, merged into a text chunk that ends them."""
    if chunks and chunks[-1].get("type") == "text":
        chunks[-1] = {**chunks[-1], "text": chunks[-1]["text"] + text}
    else:
        chunks.append({"type": "text", "text": text})


@dataclass
class _Read:
    """What the chunks of one answer say, read as they arrive."""

    texts: list[str] = field(default_factory=list)
    chunks: list[dict[str, Any]] = field(default_factory=list)
    thought: bool = False
    finish: str | None = None
    usage: dict[str, Any] | None = None
    model: str | None = None
    id: str | None = None

    def chunk(self, data: dict[str, Any]) -> None:
        """One chunk read: raises `Unreadable` for a shape it cannot read."""
        if data.get("usage") is not None:
            self.usage = as_dict(data["usage"], "usage")
        if isinstance(data.get("model"), str):
            self.model = data["model"]
        if isinstance(data.get("id"), str):
            self.id = data["id"]
        choices = as_dicts(data.get("choices", []), "choices")
        if not choices:
            return
        # One choice is asked for (`n` defaults to 1).
        choice = choices[0]
        if choice.get("delta") is not None:
            delta = as_dict(choice["delta"], "choices[0].delta")
            self._content(delta.get("content"))
        finish = choice.get("finish_reason")
        if finish is not None:
            if not isinstance(finish, str):
                raise Unreadable("choices[0].finish_reason is not a string")
            self.finish = finish

    def _content(self, content: object) -> None:
        where = "choices[0].delta.content"
        if content is None:
            return
        if isinstance(content, str):
            self._answer(content)
            return
        if not isinstance(content, list) or not all(isinstance(c, dict) for c in content):
            raise Unreadable(f"{where} is neither a string nor a list of chunks")
        for chunk in content:
            kind = chunk.get("type")
            if kind == "text":
                self._answer(_text(chunk, where))
            elif kind == "thinking":
                self._thinking(chunk, where)
            else:
                raise Unreadable(f"{where} has a chunk type {kind!r}")

    def _answer(self, text: str) -> None:
        self.texts.append(text)
        _append_text(self.chunks, text)

    def _thinking(self, chunk: dict[str, Any], where: str) -> None:
        """A thinking chunk, merged into a thinking chunk that ends the answer so far, its inner
        text chunks concatenated."""
        inner: list[dict[str, Any]] = []
        for part in as_dicts(chunk.get("thinking"), f"{where} thinking"):
            if part.get("type") != "text":
                raise Unreadable(f"{where} thinking has a chunk type {part.get('type')!r}")
            _append_text(inner, _text(part, f"{where} thinking"))
        self.thought = True
        if self.chunks and self.chunks[-1].get("type") == "thinking":
            last = self.chunks[-1]
            merged = list(last["thinking"])
            for part in inner:
                _append_text(merged, part["text"])
            self.chunks[-1] = {**last, **chunk, "thinking": merged}
        else:
            self.chunks.append({**chunk, "thinking": inner})


class MistralModel:
    """A Mistral model through the chat completions API (R174). The level is sent as
    `reasoning_effort` and recorded in `backend.reasoning_sent`."""

    def __init__(self, model_id: str, *, client: ApiClient, reasoning: Level = DEFAULT) -> None:
        self.id = model_id
        self.reasoning = reasoning
        self.backend = Backend(
            name="mistral", seeded=True, reasoning_sent=f"reasoning_effort={EFFORT[reasoning]}"
        )
        self._client = client

    @classmethod
    def from_env(cls, model_id: str, reasoning: Level) -> "MistralModel":
        """The model with its key from the environment; a `ModelSetupError` without one."""
        key = require_key(KEY_VARIABLE, KEY_ENTRY)
        client = ApiClient(BASE_URL, {"Authorization": f"Bearer {key}"})
        return cls(model_id, client=client, reasoning=reasoning)

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
        return self.converse((), prompt, params=params, seed=seed).completion

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        messages: list[dict[str, Any]] = []
        for turn in history:
            messages.append({"role": "user", "content": turn.prompt})
            messages.append({"role": "assistant", "content": _replay(turn).content})
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": self.id,
            "messages": messages,
            "stream": True,
            "max_tokens": params.max_tokens,
        }
        if seed is not None:
            body["random_seed"] = int32_seed(seed)
        body["reasoning_effort"] = EFFORT[self.reasoning]
        failed = 0
        while True:
            start = time.perf_counter()
            streamed = self._client.stream(PATH, body)
            latency = time.perf_counter() - start
            read = _Read()
            done = False
            try:
                for event in streamed.events:
                    if event.data == DONE:
                        done = True
                        break
                    read.chunk(_chunk(event))
            except Unreadable as exc:
                raise ModelCallError(f"unreadable Mistral chunk: {exc}") from exc
            if not (done and read.finish == FINISH_ERROR):
                break
            if failed >= MAX_RETRIES:
                raise ModelCallError(
                    f"Mistral answer finished {FINISH_ERROR!r} after {failed} retries "
                    f"({SERVER_STOP})"
                )
            self._client.back_off(failed)
            failed += 1
        try:
            stop_reason = _stop(read.finish, done)
            usage = as_dict(read.usage, "usage")
            input_tokens = as_count(usage, "prompt_tokens", "usage")
            output_tokens = as_count(usage, "completion_tokens", "usage")
            cached = _cached(usage)
        except Unreadable as exc:
            raise ModelCallError(f"unreadable Mistral chunk: {exc}") from exc
        if self.reasoning == "off" and read.thought:
            raise ModelSetupError(
                f"{self.id} sent thinking at reasoning off (reasoning_effort=none not "
                "honoured): a level is refused, never replaced (R170)"
            )
        text = "".join(read.texts)
        completion = Completion(
            text=text,
            stop_reason=stop_reason,
            refusal_category=None,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=latency,
            model=read.model or self.id,
            cache_read_tokens=cached,
            first_token_s=streamed.first_event_s,
            request_id=read.id or streamed.request_id,
            retries=streamed.retries + failed,
        )
        replay = _MistralReplay(read.chunks) if read.thought else text_replay(text)
        return Turn(prompt=prompt, completion=completion, replay=replay)


def _cached(usage: dict[str, Any]) -> int | None:
    """`usage.prompt_tokens_details.cached_tokens` (smoke test 2026-10-11); `None` when absent."""
    details = usage.get("prompt_tokens_details")
    if details is None:
        return None
    details = as_dict(details, "usage.prompt_tokens_details")
    if "cached_tokens" not in details:
        return None
    return as_count(details, "cached_tokens", "usage.prompt_tokens_details")


def _chunk(event: ServerEvent) -> dict[str, Any]:
    try:
        data = json.loads(event.data)
    except ValueError as exc:
        raise Unreadable(f"chunk from {PATH}: {event.data[:200]!r}") from exc
    if not isinstance(data, dict):
        raise Unreadable(f"chunk is not an object: {event.data[:200]!r}")
    return data


def _stop(finish: str | None, done: bool) -> str:
    """The stop reason the stream ends with; a `ModelCallError` for a stream that did not end
    normally or a finish reason with no stop of its own."""
    if not done:
        raise ModelCallError(f"Mistral answer not finished normally ({SERVER_STOP})")
    if finish is None:
        raise ModelCallError(f"Mistral stream ended without a finish reason ({SERVER_STOP})")
    stop = _STOPS.get(finish)
    if stop is None:
        raise ModelCallError(f"Mistral answer finished {finish!r}")
    return stop
