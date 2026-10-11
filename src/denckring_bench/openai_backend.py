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


def _int(value: object) -> int | None:
    return value if isinstance(value, int) else None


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
        }
        start = time.perf_counter()
        streamed = self._client.stream(PATH, body)
        latency = time.perf_counter() - start
        deltas: list[str] = []
        kind: str | None = None
        data: dict[str, Any] = {}
        for event in streamed.events:
            data = _event_data(event)
            kind = data.get("type")
            if kind == "response.output_text.delta":
                deltas.append(str(data.get("delta", "")))
            elif kind in TERMINAL:
                break
        else:
            raise ModelCallError(f"OpenAI answer not finished normally ({SERVER_STOP})")
        if kind == "error":
            nested = data.get("error")
            error = nested if isinstance(nested, dict) else data
            raise ModelCallError(f"OpenAI stream error {error.get('code')}: {error.get('message')}")
        response = data.get("response")
        if not isinstance(response, dict):
            raise ModelCallError(f"OpenAI {kind} event without a response")
        if kind == "response.failed":
            error = response.get("error") or {}
            raise ModelCallError(
                f"OpenAI response failed {error.get('code')}: {error.get('message')}"
            )
        stop_reason = "end_turn"
        category: str | None = None
        if kind == "response.incomplete":
            reason = (response.get("incomplete_details") or {}).get("reason")
            stop = _INCOMPLETE.get(str(reason))
            if stop is None:
                raise ModelCallError(f"OpenAI answer incomplete: {reason}")
            stop_reason = stop
            if stop == "refusal":
                category = str(reason)
        output = response.get("output") or []
        texts: list[str] = []
        for item in output:
            if item.get("type") != "message":
                continue
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    texts.append(part.get("text", ""))
                elif part.get("type") == "refusal" and stop_reason != "refusal":
                    stop_reason, category = "refusal", "refusal"
        text = "".join(texts) if output else "".join(deltas)
        usage = response.get("usage")
        if not isinstance(usage, dict):
            raise ModelCallError(f"OpenAI {kind} response without usage")
        output_details = usage.get("output_tokens_details") or {}
        input_details = usage.get("input_tokens_details") or {}
        request_id = response.get("id")
        completion = Completion(
            text=text,
            stop_reason=stop_reason,
            refusal_category=category,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            latency_s=latency,
            model=str(response.get("model") or self.id),
            thinking_tokens=_int(output_details.get("reasoning_tokens")),
            cache_read_tokens=_int(input_details.get("cached_tokens")),
            first_token_s=streamed.first_event_s,
            request_id=request_id if isinstance(request_id, str) else streamed.request_id,
            retries=streamed.retries,
        )
        replay = _OpenAIReplay(list(output)) if output else text_replay(text)
        return Turn(prompt=prompt, completion=completion, replay=replay)
