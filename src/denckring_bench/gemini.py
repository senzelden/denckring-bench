"""Gemini models through the Gemini Developer API (spec D15, R173).

`POST /v1beta/models/{model}:streamGenerateContent?alt=sse`: each server-sent event is one
`GenerateContentResponse` chunk, with no event names and no end sentinel, so the stream ended
normally only if a chunk's candidate carries a `finishReason`. The API keeps nothing: every
request carries the whole conversation, each earlier answer as the exact parts it came as (the
thought parts and every `thoughtSignature` included). The run's seed is sent, reduced to
the 32-bit integer the API takes (`api.int32_seed`).
"""

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from denckring_bench.api import (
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

BASE_URL = "https://generativelanguage.googleapis.com"
KEY_VARIABLE = "GEMINI_API_KEY"
KEY_ENTRY = "api/google"

#: `finishReason`s that are a refusal, recorded with the reason lower-cased as the category.
REFUSAL_REASONS = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE"}
)
_STOPS: dict[str, str] = {"STOP": "end_turn", "MAX_TOKENS": "max_tokens"}

#: What a model id may be: it goes into the request path, and must not change the URL (an
#: allowlist, so no escape, dot segment or separator gets through).
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class _GeminiReplay:
    """An earlier answer's parts, sent back unchanged as a later request's `model` turn."""

    parts: list[dict[str, Any]]


def text_replay(text: str) -> _GeminiReplay:
    """An answer replayed as its text alone (a saved first answer, or a placeholder, R125)."""
    return _GeminiReplay([{"text": text}])


def _replay(turn: Turn) -> _GeminiReplay:
    if not isinstance(turn.replay, _GeminiReplay):
        raise ValueError(
            "an earlier turn has no Gemini parts to replay; "
            "a conversation must be continued by the model that produced it"
        )
    return turn.replay


def thinking_config(level: Level) -> dict[str, Any]:
    """The bench's level as `thinkingConfig` (R173): `off` is a zero budget. A level the model
    does not take is refused by the API (a 400, so a `ModelSetupError`, R170), never replaced;
    a model that thinks at `off` all the same is refused by `converse`."""
    return {"thinkingBudget": 0} if level == "off" else {"thinkingLevel": level}


def _optional_count(usage: dict[str, Any], key: str) -> int | None:
    """A count Gemini leaves out of the JSON when it is zero: `None` when absent."""
    return None if key not in usage else as_count(usage, key, "usageMetadata")


@dataclass
class _Read:
    """What the chunks of one answer say, read as they arrive."""

    parts: list[dict[str, Any]]
    texts: list[str]
    finish: str | None = None
    block: str | None = None
    candidates: bool = False
    usage: dict[str, Any] | None = None
    model: str | None = None
    id: str | None = None

    def chunk(self, data: dict[str, Any]) -> None:
        """One chunk read: raises `Unreadable` for a shape it cannot read."""
        if "usageMetadata" in data:
            self.usage = as_dict(data["usageMetadata"], "usageMetadata")
        if isinstance(data.get("modelVersion"), str):
            self.model = data["modelVersion"]
        if isinstance(data.get("responseId"), str):
            self.id = data["responseId"]
        if "promptFeedback" in data:
            feedback = as_dict(data["promptFeedback"], "promptFeedback")
            reason = feedback.get("blockReason")
            if reason is not None:
                if not isinstance(reason, str):
                    raise Unreadable("promptFeedback.blockReason is not a string")
                self.block = reason
        candidates = as_dicts(data.get("candidates", []), "candidates")
        if not candidates:
            return
        # One candidate is asked for (`candidateCount` defaults to 1).
        self.candidates = True
        candidate = candidates[0]
        if "content" in candidate:
            content = as_dict(candidate["content"], "candidates[0].content")
            for part in as_dicts(content.get("parts", []), "candidates[0].content.parts"):
                if "text" in part:
                    text = part["text"]
                    if not isinstance(text, str):
                        raise Unreadable("candidates[0].content.parts text is not a string")
                    if part.get("thought") is not True:
                        self.texts.append(text)
                self.parts.append(part)
        if "finishReason" in candidate:
            finish = candidate["finishReason"]
            if not isinstance(finish, str):
                raise Unreadable("candidates[0].finishReason is not a string")
            self.finish = finish


class GeminiModel:
    """A Gemini model through the Gemini Developer API (R173). The level is sent as
    `thinkingConfig` and recorded in `backend.reasoning_sent`."""

    def __init__(self, model_id: str, *, client: ApiClient, reasoning: Level = DEFAULT) -> None:
        if not _MODEL_ID.fullmatch(model_id):
            raise ModelSetupError(
                f"model id {model_id!r} cannot go into a URL path (letters, digits, '.', '_' "
                "and '-' only, starting with a letter or digit)"
            )
        self.id = model_id
        self.reasoning = reasoning
        sent = ",".join(f"{k}={v}" for k, v in thinking_config(reasoning).items())
        self.backend = Backend(name="gemini", seeded=True, reasoning_sent=sent)
        self._client = client
        self._path = f"/v1beta/models/{model_id}:streamGenerateContent?alt=sse"

    @classmethod
    def from_env(cls, model_id: str, reasoning: Level) -> "GeminiModel":
        """The model with its key from the environment; a `ModelSetupError` without one."""
        key = require_key(KEY_VARIABLE, KEY_ENTRY)
        client = ApiClient(BASE_URL, {"x-goog-api-key": key})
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
        contents: list[dict[str, Any]] = []
        for turn in history:
            contents.append({"role": "user", "parts": [{"text": turn.prompt}]})
            contents.append({"role": "model", "parts": _replay(turn).parts})
        contents.append({"role": "user", "parts": [{"text": prompt}]})
        config: dict[str, Any] = {"maxOutputTokens": params.max_tokens}
        if seed is not None:
            config["seed"] = int32_seed(seed)
        config["thinkingConfig"] = thinking_config(self.reasoning)
        body: dict[str, Any] = {"contents": contents, "generationConfig": config}
        start = time.perf_counter()
        streamed = self._client.stream(self._path, body)
        latency = time.perf_counter() - start
        read = _Read(parts=[], texts=[])
        try:
            for event in streamed.events:
                data = self._chunk(event)
                if "error" in data:
                    raise ModelCallError(f"Gemini stream error {_message(data['error'])}")
                read.chunk(data)
            stop_reason, category = self._stop(read)
            usage = as_dict(read.usage, "usageMetadata")
            input_tokens = as_count(usage, "promptTokenCount", "usageMetadata")
            answer = _optional_count(usage, "candidatesTokenCount")
            thinking = _optional_count(usage, "thoughtsTokenCount")
            cached = _optional_count(usage, "cachedContentTokenCount")
        except Unreadable as exc:
            raise ModelCallError(f"unreadable Gemini chunk: {exc}") from exc
        if self.reasoning == "off" and thinking:
            # Smoke test 2026-10-11: Gemini 3 models take `thinkingBudget` 0 and think anyway.
            raise ModelSetupError(
                f"{self.id} thought {thinking} tokens at reasoning off (thinkingBudget=0 not "
                "honoured): the model has no off level, and a level is refused, never replaced "
                "(R170)"
            )
        text = "".join(read.texts)
        completion = Completion(
            text=text,
            stop_reason=stop_reason,
            refusal_category=category,
            input_tokens=input_tokens,
            output_tokens=(answer or 0) + (thinking or 0),
            latency_s=latency,
            model=read.model or self.id,
            thinking_tokens=thinking,
            cache_read_tokens=cached,
            first_token_s=streamed.first_event_s,
            request_id=read.id or streamed.request_id,
            retries=streamed.retries,
        )
        replay = _GeminiReplay(read.parts) if read.parts else text_replay(text)
        return Turn(prompt=prompt, completion=completion, replay=replay)

    def _chunk(self, event: ServerEvent) -> dict[str, Any]:
        try:
            data = json.loads(event.data)
        except ValueError as exc:
            raise Unreadable(f"chunk from {self._path}: {event.data[:200]!r}") from exc
        if not isinstance(data, dict):
            raise Unreadable(f"chunk is not an object: {event.data[:200]!r}")
        return data

    @staticmethod
    def _stop(read: _Read) -> tuple[str, str | None]:
        """The stop reason and refusal category the chunks end with; a `ModelCallError` for a
        stream that did not end normally or a finish reason with no stop of its own."""
        if read.finish is None:
            if read.block is not None and not read.candidates:
                return "refusal", read.block.lower()
            raise ModelCallError(f"Gemini answer not finished normally ({SERVER_STOP})")
        if read.finish in REFUSAL_REASONS:
            return "refusal", read.finish.lower()
        stop = _STOPS.get(read.finish)
        if stop is None:
            raise ModelCallError(f"Gemini answer finished {read.finish!r}")
        return stop, None


def _message(error: object) -> str:
    """A provider error object as `code: message`, or as it came when not an object."""
    if isinstance(error, dict):
        return f"{error.get('code')}: {error.get('message')}"
    return repr(error)
