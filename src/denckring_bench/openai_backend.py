"""OpenAI models through the Responses API (spec D15, R172).

`POST /v1/responses`, streamed, with `store: false`: the API keeps nothing, so every request
carries the whole conversation, each earlier answer as the exact output items it came as (the
reasoning items with their `encrypted_content`). No seed is sent: the API takes none.
"""

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from denckring_bench.api import ApiClient, ServerEvent, require_key
from denckring_bench.models import (
    SERVER_STOP,
    Backend,
    Completion,
    ModelCallError,
    SamplingParams,
    Turn,
)
from denckring_bench.reasoning import DEFAULT, Level

BASE_URL = "https://api.openai.com"
KEY_VARIABLE = "OPENAI_API_KEY"
KEY_ENTRY = "api/openai"
PATH = "/v1/responses"

#: The bench's level as `reasoning.effort` (R167): `off` is `none`. A level the model does not
#: take is refused by the API (a 400, so a `ModelSetupError`, R170), never replaced.
EFFORT: dict[Level, str] = {"off": "none", "low": "low", "medium": "medium", "high": "high"}

TERMINAL = frozenset({"response.completed", "response.incomplete", "response.failed", "error"})

#: `incomplete_details.reason` as the bench's stop reason; another reason is a `ModelCallError`.
_INCOMPLETE: dict[str, str] = {"max_output_tokens": "max_tokens", "content_filter": "refusal"}


@dataclass(frozen=True)
class _OpenAIReplay:
    """An earlier answer's output items, sent back unchanged in a later request's `input`."""

    items: list[dict[str, Any]]


def text_replay(text: str) -> _OpenAIReplay:
    """An answer replayed as its text alone (a saved first answer, or a placeholder, R125)."""
    return _OpenAIReplay([{"role": "assistant", "content": text}])


def _replay(turn: Turn) -> _OpenAIReplay:
    if not isinstance(turn.replay, _OpenAIReplay):
        raise ValueError(
            "an earlier turn has no OpenAI output items to replay; "
            "a conversation must be continued by the model that produced it"
        )
    return turn.replay


def _event_data(event: ServerEvent) -> dict[str, Any]:
    try:
        data = json.loads(event.data)
    except ValueError as exc:
        raise ModelCallError(f"unreadable event from {PATH}: {event.data[:200]!r}") from exc
    if not isinstance(data, dict):
        raise ModelCallError(f"unreadable event from {PATH}: {event.data[:200]!r}")
    return data


class _Unreadable(Exception):
    """A provider payload not of the documented shape; `converse` reports it as a
    `ModelCallError` naming the event."""


def _dict(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _Unreadable(f"{where} is not an object")
    return value


def _dicts(value: object, where: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise _Unreadable(f"{where} is not a list of objects")
    return value


def _count(usage: dict[str, Any], key: str, where: str) -> int:
    value = usage.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise _Unreadable(f"{where}.{key} missing or not an integer")
    return value


def _optional_count(details: object, key: str) -> int | None:
    value = details.get(key) if isinstance(details, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _message(error: object) -> str:
    """A provider error object as `code: message`, or as it came when not an object."""
    if isinstance(error, dict):
        return f"{error.get('code')}: {error.get('message')}"
    return repr(error)


@dataclass(frozen=True)
class _Answer:
    text: str
    stop_reason: str
    category: str | None
    output: list[dict[str, Any]]
    usage: dict[str, Any]
    model: object
    id: object


def _answer(kind: str, response: dict[str, Any], deltas: list[str]) -> _Answer:
    """The terminal response read: raises `_Unreadable` for a shape it cannot read and
    `ModelCallError` for an incomplete reason with no stop of its own."""
    stop_reason = "end_turn"
    category: str | None = None
    if kind == "response.incomplete":
        details = _dict(response.get("incomplete_details"), "response.incomplete_details")
        reason = details.get("reason")
        stop = _INCOMPLETE.get(reason) if isinstance(reason, str) else None
        if stop is None:
            raise ModelCallError(f"OpenAI answer incomplete: {reason!r}")
        stop_reason = stop
        if stop == "refusal":
            category = str(reason)
    raw_output = response.get("output")
    output = [] if raw_output is None else _dicts(raw_output, "response.output")
    texts: list[str] = []
    for index, item in enumerate(output):
        if item.get("type") != "message":
            continue
        where = f"response.output[{index}].content"
        for part in _dicts(item.get("content", []), where):
            if part.get("type") == "output_text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise _Unreadable(f"{where} output_text without a string text")
                texts.append(text)
            elif part.get("type") == "refusal" and stop_reason != "refusal":
                stop_reason, category = "refusal", "refusal"
    usage = _dict(response.get("usage"), "response.usage")
    for key in ("input_tokens", "output_tokens"):
        _count(usage, key, "usage")
    return _Answer(
        text="".join(texts) if output else "".join(deltas),
        stop_reason=stop_reason,
        category=category,
        output=output,
        usage=usage,
        model=response.get("model"),
        id=response.get("id"),
    )


class OpenAIModel:
    """An OpenAI model through the Responses API (R172). The level is sent as
    `reasoning.effort` and recorded in `backend.reasoning_sent`."""

    def __init__(self, model_id: str, *, client: ApiClient, reasoning: Level = DEFAULT) -> None:
        self.id = model_id
        self.reasoning = reasoning
        self.backend = Backend(
            name="openai", seeded=False, reasoning_sent=f"effort={EFFORT[reasoning]}"
        )
        self._client = client

    @classmethod
    def from_env(cls, model_id: str, reasoning: Level) -> "OpenAIModel":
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
        # `seed` is ignored: the Responses API takes none (`backend.seeded` is false).
        items: list[dict[str, Any]] = []
        for turn in history:
            items.append({"role": "user", "content": turn.prompt})
            items.extend(_replay(turn).items)
        items.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": self.id,
            "input": items,
            "stream": True,
            "store": False,
            "max_output_tokens": params.max_tokens,
            "reasoning": {"effort": EFFORT[self.reasoning]},
            # Already the default under `store: false`; asked for so a change of default cannot
            # drop what a later turn must send back (R172).
            "include": ["reasoning.encrypted_content"],
        }
        start = time.perf_counter()
        streamed = self._client.stream(PATH, body)
        latency = time.perf_counter() - start
        deltas: list[str] = []
        kind: object = None
        data: dict[str, Any] = {}
        for event in streamed.events:
            data = _event_data(event)
            kind = data.get("type")
            if kind == "response.output_text.delta":
                delta = data.get("delta")
                if not isinstance(delta, str):
                    raise ModelCallError(f"unreadable OpenAI {kind}: delta is not a string")
                deltas.append(delta)
            elif isinstance(kind, str) and kind in TERMINAL:
                break
        else:
            raise ModelCallError(f"OpenAI answer not finished normally ({SERVER_STOP})")
        assert isinstance(kind, str)  # a terminal event ended the loop
        if kind == "error":
            nested = data.get("error")
            raise ModelCallError(
                f"OpenAI stream error {_message(nested if isinstance(nested, dict) else data)}"
            )
        try:
            response = _dict(data.get("response"), "response")
            if kind == "response.failed":
                raise ModelCallError(f"OpenAI response failed {_message(response.get('error'))}")
            answer = _answer(kind, response, deltas)
        except _Unreadable as exc:
            raise ModelCallError(f"unreadable OpenAI {kind}: {exc}") from exc
        output = answer.output
        text = answer.text
        completion = Completion(
            text=text,
            stop_reason=answer.stop_reason,
            refusal_category=answer.category,
            input_tokens=answer.usage["input_tokens"],
            output_tokens=answer.usage["output_tokens"],
            latency_s=latency,
            model=answer.model if isinstance(answer.model, str) and answer.model else self.id,
            thinking_tokens=_optional_count(
                answer.usage.get("output_tokens_details"), "reasoning_tokens"
            ),
            cache_read_tokens=_optional_count(
                answer.usage.get("input_tokens_details"), "cached_tokens"
            ),
            first_token_s=streamed.first_event_s,
            request_id=answer.id if isinstance(answer.id, str) else streamed.request_id,
            retries=streamed.retries,
        )
        replay = _OpenAIReplay(list(output)) if output else text_replay(text)
        return Turn(prompt=prompt, completion=completion, replay=replay)
