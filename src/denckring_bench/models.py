"""Model clients: send a prompt, alone or after earlier turns, get one recorded completion.

Two backends: the Anthropic Messages API (`AnthropicModel`) and a local Ollama server's native
chat API (`OllamaModel`). Each call may carry a seed (the instance's, `run.call_seed`); a backend
that takes one says so in its `Backend.seeded`, and the Anthropic one ignores it.

Every Anthropic request is streamed and read back through the SDK's `get_final_message()`
(ruling R53): a non-streaming request with a large `max_tokens` is refused client-side by the
SDK, and streaming keeps the connection alive for as long as the answer takes. The final message
is the same `Message` the non-streaming call returns, so everything recorded from it is too.

No sampling knobs beyond `max_tokens` and `effort`: the default model rejects non-default
temperature/top_p. No refusal `fallbacks` either: a fallback would silently swap the model being
measured, so a refusal is recorded as a refusal.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar, cast

import anthropic
import httpx2
from anthropic.lib.streaming import MessageStreamManager
from anthropic.types import ContentBlock, Message, MessageParam, TextBlock
from pydantic import (
    BaseModel,
    ConfigDict,
    SerializerFunctionWrapHandler,
    ValidationError,
    model_serializer,
    model_validator,
)

from denckring_bench.reasoning import DEFAULT, OLLAMA_LEVELS, Level

Effort = Literal["low", "medium", "high", "xhigh", "max"]

#: SDK retries per request for the default client (ruling R56): the SDK's default of 2, with
#: backoff up to 8 s, turns an overload burst of more than about ten seconds into recorded
#: errors across a run of hundreds of calls.
MAX_RETRIES = 6

#: What a call's error says when Ollama ended its stream without the final chunk (R162): the
#: server stopped the answer, not the model. Such a call counts as a failure, and
#: `Aggregates.server_stop_rate` reads this text to label it (ruling R166).
SERVER_STOP = "the stream ended without its final chunk"


class ModelCallError(Exception):
    """A model call failed in transport or at the provider, not in this repository's code.

    The run loop records it per instance (ruling R22, narrowed by R54), as it does the
    `anthropic` SDK's own API errors. Test doubles raise it to simulate a failed call;
    `AnthropicModel` raises it only for a transport error while reading a stream, which the SDK
    does not wrap in its own error hierarchy.
    """


class ModelSetupError(Exception):
    """A model cannot be used as configured: a missing key, a refused request, an unknown model.

    Not a `ModelCallError`, so the run loop's per-instance catch never records it: the run
    stops, and the CLI exits 2 keeping the journal (R171).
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
    #: Per-call accounting (R175); each is `None`, and omitted from the JSON, when the backend
    #: does not report it (and in every result written before they existed).
    thinking_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    #: Seconds from the request to the first event or chunk of the stream.
    first_token_s: float | None = None
    request_id: str | None = None
    retries: int | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for key in _ACCOUNTING_FIELDS:
                if data.get(key) is None:
                    data.pop(key, None)
        return data


_ACCOUNTING_FIELDS = (
    "thinking_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "first_token_s",
    "request_id",
    "retries",
)


class SamplingParams(BaseModel):
    """Request parameters recorded in the manifest. `effort=None` means the API default."""

    model_config = ConfigDict(frozen=True)

    #: Not a run's budget: that comes from the protocol (`protocol.toml`, R159) via the CLI.
    max_tokens: int = 16000
    effort: Effort | None = None
    #: The run's reasoning level (R167); omitted when `None`, so a result written before the
    #: scale rewrites byte for byte.
    reasoning: Level | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("reasoning") is None:
            data.pop("reasoning", None)
        return data


@dataclass(frozen=True)
class Turn:
    """One exchange of a conversation: the user prompt and the model's answer to it.

    `replay` is the answer as the provider returned it, which a later request must send back
    unmodified (for Anthropic, every content block, thinking included, ruling R32; for Ollama,
    the answer's `content`, thinking left out, R58). It is opaque to the bench, lives only for
    the run, and is never written to the result JSON.
    """

    prompt: str
    completion: Completion
    replay: object = None


class OllamaInfo(BaseModel):
    """What a local run is reproduced from, beyond the model name (plan Task O)."""

    model_config = ConfigDict(frozen=True)

    url: str
    #: `/api/version`.
    server_version: str
    #: The model's name as the server lists it, and its weights' digest (`/api/tags`).
    model: str
    digest: str
    family: str
    parameter_size: str
    quantization_level: str
    #: The model's trained context length (`/api/show` `model_info`); `None` if not reported.
    context_length: int | None
    #: `/api/show` `capabilities`, e.g. `completion`, `thinking`.
    capabilities: list[str]
    #: `think` as sent: a level name for a model with levels (R167), else `True`/`False` for a
    #: model with the `thinking` capability, `None` for one without, to which the field is not
    #: sent (ruling R58).
    think: bool | str | None
    #: The level names the decision rested on (the server's `thinking.values`, else the family's
    #: table, R167); `None` for a model without levels, and then omitted.
    think_levels: list[str] | None = None
    #: `options.num_ctx` sent with every request.
    num_ctx: int
    #: `options.num_gpu` (layers offloaded to the GPU) sent with every request; `None` when not
    #: sent, so the model's own setting applies (ruling R59).
    num_gpu: int | None = None
    #: The Modelfile `parameters` as `/api/show` returns them (one `name value` per line, e.g.
    #: `temperature 1`), i.e. the defaults the server applied; `None` if it reports none.
    parameters: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("think_levels") is None:
            data.pop("think_levels", None)
        return data


class AnswersSource(BaseModel):
    """Where a scored run's answers came from (spec D19, ruling R204): an answers file written by
    a harness outside the bench, for the units of the frozen set's `frozen_version`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The SHA-256 of the answers file's bytes.
    sha256: str
    #: `frozen.FROZEN_VERSION` of the frozen file the answers were scored against.
    frozen_version: str


class Backend(BaseModel):
    """Which kind of model answered, recorded in the manifest. `answers` is no model the bench
    called: a run `score` made from an outside harness's answers file (R204)."""

    model_config = ConfigDict(frozen=True)

    name: Literal["anthropic", "ollama", "openai", "gemini", "mistral", "fake", "answers"]
    #: The backend sends each call's seed to the model (`Manifest.call_seed_rule` then says how
    #: it is derived); `False` means the seed is ignored.
    seeded: bool = False
    ollama: OllamaInfo | None = None
    #: The provider setting the reasoning level was sent as, e.g. `effort=high` (R167); omitted
    #: when `None`, so a result written before the scale rewrites byte for byte.
    reasoning_sent: str | None = None
    #: The answers file of an `answers` run, and only of one (R204); omitted when `None`, so
    #: every other result writes back byte for byte.
    answers: AnswersSource | None = None

    @model_validator(mode="after")
    def _answers_go_with_their_backend(self) -> Backend:
        if (self.name == "answers") != (self.answers is not None):
            raise ValueError("backend answers and its answers source go together")
        return self

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for key in ("reasoning_sent", "answers"):
                if data.get(key) is None:
                    data.pop(key, None)
        return data


ANTHROPIC_BACKEND = Backend(name="anthropic")
#: The backends that call a provider's API (spec D15): a replayed answer there is its text alone,
#: so its thinking is dropped and a refused or empty one needs a placeholder (R125, R135).
API_BACKENDS: frozenset[str] = frozenset({"anthropic", "openai", "gemini", "mistral"})
FAKE_BACKEND = Backend(name="fake")


class Model(Protocol):
    id: str
    backend: Backend

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion: ...

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        """Answer `prompt` as the next user turn after `history`, which this model produced.

        `seed` is the call's sampling seed; a backend without one (`backend.seeded` false)
        ignores it.
        """
        ...


#: The Messages API's refusals of the request itself (400, 401, 403, 404): `ModelSetupError`s,
#: except a 400 about the credit balance (`_is_billing`).
_REFUSED = (
    anthropic.BadRequestError,
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
)


def _is_billing(message: str) -> bool:
    """An Anthropic 400 that says the credit balance or billing stops the call, not the
    request's shape (R171)."""
    lowered = message.lower()
    return "credit balance" in lowered or "billing" in lowered


@dataclass(frozen=True)
class _Sent:
    """A streamed Anthropic reply: the final message and the seconds to its first event."""

    message: Message
    first_token_s: float | None


class AnthropicModel:
    """Claude through the Messages API. The reasoning level (R167) is the model's, not the
    request's: `off` sends `thinking={"type": "disabled"}`, a level sends `output_config`
    `effort`, and `backend.reasoning_sent` records which."""

    def __init__(
        self,
        model_id: str = "claude-sonnet-5-5",
        client: anthropic.Anthropic | None = None,
        *,
        reasoning: Level = DEFAULT,
    ) -> None:
        self.id = model_id
        self.reasoning = reasoning
        self.backend = Backend(
            name="anthropic",
            reasoning_sent="thinking=disabled" if reasoning == "off" else f"effort={reasoning}",
        )
        self._client = (
            client if client is not None else anthropic.Anthropic(max_retries=MAX_RETRIES)
        )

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
        # `seed` is ignored: the Messages API takes none (`backend.seeded` is false).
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
        sent = self._send(messages, params)
        latency = time.perf_counter() - start
        response = sent.message
        details = response.usage.output_tokens_details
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
            thinking_tokens=None if details is None else details.thinking_tokens,
            cache_read_tokens=response.usage.cache_read_input_tokens,
            cache_write_tokens=response.usage.cache_creation_input_tokens,
            first_token_s=sent.first_token_s,
            request_id=getattr(response, "_request_id", None),
        )
        return Turn(prompt=prompt, completion=completion, replay=response.content)

    def _send(self, messages: list[MessageParam], params: SamplingParams) -> _Sent:
        """The one place a request leaves the process (the test suite guards it).

        Streams the request and returns the SDK's accumulated final message (ruling R53) with
        the time to the stream's first event (R175).
        """
        start = time.perf_counter()
        first: float | None = None
        opened = False
        try:
            with self._stream(messages, params) as stream:
                opened = True
                for _ in stream:
                    first = time.perf_counter() - start
                    break
                message = stream.get_final_message()
        except (httpx2.TransportError, httpx2.DecodingError) as exc:
            # A connection lost mid-stream, or a body whose content-encoding breaks off
            # (R55). The SDK retries only the errors of opening the request.
            raise ModelCallError(f"{type(exc).__name__} while streaming: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            # anthropic 2.x wraps the same mid-stream errors as an APIConnectionError; the
            # transport error is its cause. An error of opening the request stays the SDK's.
            cause = exc.__cause__
            if not opened or not isinstance(cause, (httpx2.TransportError, httpx2.DecodingError)):
                raise
            raise ModelCallError(f"{type(cause).__name__} while streaming: {cause}") from cause
        except _REFUSED as exc:
            # R167, R170: a level the model does not take, a wrong model id or a bad key is the
            # same for every call, so the run stops; a spent credit balance stays this
            # instance's recorded error (R171).
            if isinstance(exc, anthropic.BadRequestError) and _is_billing(exc.message):
                raise
            raise ModelSetupError(f"HTTP {exc.status_code} from Anthropic: {exc.message}") from exc
        if message.stop_reason is None:
            # The API always sends one in `message_delta`. Without it the body ended early but
            # cleanly, and the snapshot is a partial answer with placeholder usage, which the
            # non-streaming path could never return.
            raise ModelCallError("stream ended before message_delta (no stop_reason)")
        return _Sent(message, first)

    def _stream(self, messages: list[MessageParam], params: SamplingParams) -> MessageStreamManager:
        if self.reasoning == "off":
            return self._client.messages.stream(
                model=self.id,
                max_tokens=params.max_tokens,
                messages=messages,
                thinking={"type": "disabled"},
            )
        return self._client.messages.stream(
            model=self.id,
            max_tokens=params.max_tokens,
            messages=messages,
            output_config={"effort": self.reasoning},
        )


def _replay(turn: Turn) -> list[ContentBlock]:
    """An earlier answer's content blocks, exactly as the SDK returned them."""
    if not isinstance(turn.replay, list):
        raise ValueError(
            "an earlier turn has no Anthropic content to replay; "
            "a conversation must be continued by the model that produced it"
        )
    return cast(list[ContentBlock], turn.replay)


# --- Ollama (plan Task O, rulings R57, R58) ---------------------------------------------------

DEFAULT_OLLAMA_URL = "http://localhost:11434"

#: `options.num_ctx` unless `--num-ctx` says otherwise. Ollama's own default context (a few
#: thousand tokens) would silently drop the start of a long conversation or cut a long answer,
#: so every request sets it: room for protocol "1"'s 32000 `max_tokens` (thinking and answer
#: together), the prompt and a turns conversation's history; it fits gpt-oss 20b on a 16 GB GPU
#: (spec D14). It must not exceed the model's trained context length (`connect` refuses that).
DEFAULT_NUM_CTX = 40960


def _chunk_content(chunk: dict[str, Any]) -> str:
    """The text one streamed chunk carries (absent: none); anything else is a malformed body."""
    message = chunk.get("message", {})
    content = message.get("content", "") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise ModelCallError("malformed body from Ollama /api/chat: chunk message content")
    return content


#: Per-request timeouts. A streamed answer's read timeout is the longest silence between chunks
#: (not the whole generation); ten minutes without a chunk is a hung server and becomes a
#: recorded `ModelCallError` (R162).
OLLAMA_TIMEOUT = httpx2.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)

#: `done_reason` to the stop reasons the bench grades on (`truncated` counts `max_tokens`).
_DONE_REASONS = {"stop": "end_turn", "length": "max_tokens"}


class OllamaClient:
    """JSON over HTTP to one Ollama server.

    An HTTP error status, a transport or decoding error and a body that is not a JSON object
    are `ModelCallError`s (recorded per instance, ruling R54); anything else propagates.
    `_send` is the one place a request leaves the process (the test suite guards it).
    """

    def __init__(
        self, url: str = DEFAULT_OLLAMA_URL, *, transport: httpx2.BaseTransport | None = None
    ) -> None:
        self.url = url.rstrip("/")
        self._transport = transport
        self._http = httpx2.Client(base_url=self.url, transport=transport, timeout=OLLAMA_TIMEOUT)

    def get(self, path: str) -> dict[str, Any]:
        return self._json("GET", path, None)

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._json("POST", path, body)

    def _json(self, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        try:
            response = self._send(method, path, body)
        except httpx2.HTTPError as exc:
            raise ModelCallError(f"{type(exc).__name__} from Ollama {path}: {exc}") from exc
        if not response.is_success:
            try:
                detail = response.json().get("error")
            except (ValueError, AttributeError):
                detail = None
            raise ModelCallError(
                f"HTTP {response.status_code} from Ollama {path}: {detail or response.text[:200]}"
            )
        try:
            data = response.json()
        except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
            raise ModelCallError(f"malformed body from Ollama {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ModelCallError(f"malformed body from Ollama {path}: not a JSON object")
        return data

    def post_stream(
        self, path: str, body: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], float | None]:
        """POST `body` and return every NDJSON line of the reply, parsed, in order, with the
        seconds to the first line (R175)."""
        start = time.perf_counter()
        first: float | None = None
        try:
            response = self._send("POST", path, body, stream=True)
        except httpx2.HTTPError as exc:
            raise ModelCallError(f"{type(exc).__name__} from Ollama {path}: {exc}") from exc
        try:
            if not response.is_success:
                try:
                    response.read()
                    detail = response.json().get("error")
                except (ValueError, AttributeError):
                    detail = None
                raise ModelCallError(
                    f"HTTP {response.status_code} from Ollama {path}: "
                    f"{detail or response.text[:200]}"
                )
            chunks: list[dict[str, Any]] = []
            for line in response.iter_lines():
                if not line.strip():
                    continue
                if first is None:
                    first = time.perf_counter() - start
                try:
                    chunk = json.loads(line)
                except ValueError as exc:
                    raise ModelCallError(f"malformed body from Ollama {path}: {exc}") from exc
                if not isinstance(chunk, dict):
                    raise ModelCallError(f"malformed body from Ollama {path}: not a JSON object")
                if "error" in chunk:
                    raise ModelCallError(f"error from Ollama {path}: {chunk['error']}")
                chunks.append(chunk)
            return chunks, first
        except httpx2.HTTPError as exc:
            raise ModelCallError(f"{type(exc).__name__} from Ollama {path}: {exc}") from exc
        finally:
            response.close()

    def _send(
        self, method: str, path: str, body: dict[str, Any] | None, *, stream: bool = False
    ) -> httpx2.Response:
        request = self._http.build_request(method, path, json=body)
        return self._http.send(request, stream=stream)


class OllamaSetupError(ValueError):
    """A run the server's model cannot serve as asked; `option` names the CLI flag at fault."""

    def __init__(self, message: str, *, option: str) -> None:
        super().__init__(message)
        self.option = option


_T = TypeVar("_T", bound=BaseModel)


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)


class _Tag(_Strict):
    class Details(_Strict):
        family: str
        parameter_size: str
        quantization_level: str

    name: str
    digest: str
    details: Details


class _Tags(_Strict):
    models: list[_Tag]


class _Thinking(_Strict):
    #: A newer server's levels (`true`/`false` entries are not level names and are dropped).
    values: list[str | bool] = []


class _Show(_Strict):
    capabilities: list[str] = []
    thinking: _Thinking | None = None
    model_info: dict[str, Any] = {}
    parameters: str | None = None


class _Version(_Strict):
    version: str


class _ChatMessage(_Strict):
    content: str


class _ChatResponse(_Strict):
    model: str
    message: _ChatMessage
    done: bool
    done_reason: str | None = None
    #: Ollama omits a zero count.
    prompt_eval_count: int = 0
    eval_count: int = 0


def _parse(kind: type[_T], data: dict[str, Any], path: str) -> _T:
    try:
        return kind.model_validate(data)
    except ValidationError as exc:
        raise ModelCallError(f"malformed body from Ollama {path}: {exc}") from exc


@dataclass(frozen=True)
class _OllamaReplay:
    """An earlier Ollama answer's `content`, sent back as it came (its thinking never is)."""

    content: str


class OllamaModel:
    """A model served by a local Ollama server, through its native `POST /api/chat`.

    Sampling (ruling R57): the bench sets no temperature, top_p or top_k, so the model's own
    defaults apply (`info.parameters` records them); it sends `options.seed` (the call's seed),
    `options.num_predict` (`max_tokens`, which bounds thinking and answer together),
    `options.num_ctx` and, if set, `options.num_gpu` (R59). Thinking
    (R58): `think` is sent to a model with the `thinking` capability, as `info.think` says; its
    thinking text is neither graded nor replayed. Requests are streamed (R162); Ollama
    0.24.0's non-streamed reply lost its end on some long gpt-oss generations (spec D14).

    A `done_reason` other than `stop` or `length`, an unfinished answer, and an answer that
    filled `num_ctx` (Ollama would have shifted the context, dropping the conversation's start)
    are `ModelCallError`s. Tokens are Ollama's `prompt_eval_count` and `eval_count`: the latter
    includes thinking (verified). Whether `prompt_eval_count` counts a conversation prefix
    still cached from an earlier call is unverified, so a repair turn's input tokens may be
    lower than it sent.
    """

    def __init__(self, info: OllamaInfo, *, client: OllamaClient) -> None:
        self.id = info.model
        self.info = info
        sent = None if info.think is None else f"think={json.dumps(info.think)}"
        self.backend = Backend(name="ollama", seeded=True, ollama=info, reasoning_sent=sent)
        self._client = client

    @classmethod
    def connect(
        cls,
        model_id: str,
        *,
        client: OllamaClient,
        reasoning: Level = DEFAULT,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_gpu: int | None = None,
    ) -> OllamaModel:
        """Ask the server what `model_id` is and check it can serve the run as asked.

        Raises `ModelCallError` if the server cannot be asked (or does not know the model), and
        `OllamaSetupError` for a `reasoning` level the model does not take (R167), or a `num_ctx`
        beyond the model's context length. A model with levels (the server's `thinking.values`,
        else `OLLAMA_LEVELS` for its family) takes `off` and those; a thinking model without
        takes `off` and `high` (`think: true`); one without thinking takes `off` only.
        """
        version = _parse(_Version, client.get("/api/version"), "/api/version")
        tags = _parse(_Tags, client.get("/api/tags"), "/api/tags")
        show = _parse(_Show, client.post("/api/show", {"model": model_id}), "/api/show")
        names = {model_id, f"{model_id}:latest"}
        tag = next((t for t in tags.models if t.name in names), None)
        if tag is None:
            raise ModelCallError(f"Ollama at {client.url} does not list {model_id!r}")
        thinks = "thinking" in show.capabilities
        levels: list[str] | None = None
        if thinks:
            reported = [
                v for v in (show.thinking.values if show.thinking else []) if isinstance(v, str)
            ]
            levels = reported or list(OLLAMA_LEVELS.get(tag.details.family, ())) or None
        think: bool | str | None
        if not thinks:
            takes = ["off"]
            think = None
        elif levels is not None:
            takes = ["off", *levels]
            think = False if reasoning == "off" else reasoning
        else:
            takes = ["off", "high"]
            think = reasoning == "high" if reasoning in takes else None
        if reasoning not in takes:
            what = (
                f"{tag.name} has no thinking (capabilities: "
                f"{', '.join(show.capabilities) or 'none'}); run it with --reasoning off"
                if not thinks
                else f"{tag.name} takes {', '.join(takes)}, not {reasoning}"
            )
            raise OllamaSetupError(what, option="--reasoning")
        context_length = next(
            (
                value
                for key, value in show.model_info.items()
                if key.endswith(".context_length") and isinstance(value, int)
            ),
            None,
        )
        if num_ctx < 1 or (context_length is not None and num_ctx > context_length):
            raise OllamaSetupError(
                f"num_ctx {num_ctx} is outside 1..{context_length}, {tag.name}'s context length",
                option="--num-ctx",
            )
        info = OllamaInfo(
            url=client.url,
            server_version=version.version,
            model=tag.name,
            digest=tag.digest,
            family=tag.details.family,
            parameter_size=tag.details.parameter_size,
            quantization_level=tag.details.quantization_level,
            context_length=context_length,
            capabilities=show.capabilities,
            think=think,
            think_levels=levels,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            parameters=show.parameters,
        )
        return cls(info, client=client)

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
        if params.effort is not None:
            raise ValueError("Ollama has no effort setting; a local run's effort is None")
        messages: list[dict[str, str]] = []
        for turn in history:
            messages.append({"role": "user", "content": turn.prompt})
            messages.append({"role": "assistant", "content": _ollama_replay(turn).content})
        messages.append({"role": "user", "content": prompt})
        options: dict[str, int] = {"num_predict": params.max_tokens, "num_ctx": self.info.num_ctx}
        if seed is not None:
            options["seed"] = seed
        if self.info.num_gpu is not None:
            options["num_gpu"] = self.info.num_gpu
        body: dict[str, Any] = {
            "model": self.id,
            "messages": messages,
            "stream": True,
            "options": options,
        }
        if self.info.think is not None:
            body["think"] = self.info.think
        start = time.perf_counter()
        chunks, first_token_s = self._client.post_stream("/api/chat", body)
        latency = time.perf_counter() - start
        final = chunks[-1] if chunks and chunks[-1].get("done") is True else None
        if final is None:
            raise ModelCallError(f"Ollama answer not finished normally ({SERVER_STOP})")
        text = "".join(_chunk_content(chunk) for chunk in chunks)
        response = _parse(
            _ChatResponse,
            {**final, "message": {"role": "assistant", "content": text}},
            "/api/chat",
        )
        stop_reason = _DONE_REASONS.get(response.done_reason or "")
        if not response.done or stop_reason is None:
            raise ModelCallError(
                f"Ollama answer not finished normally (done={response.done}, "
                f"done_reason={response.done_reason!r})"
            )
        if response.prompt_eval_count + response.eval_count >= self.info.num_ctx:
            raise ModelCallError(
                f"Ollama context full: {response.prompt_eval_count} prompt + "
                f"{response.eval_count} generated tokens reach num_ctx {self.info.num_ctx}"
            )
        completion = Completion(
            text=response.message.content,
            stop_reason=stop_reason,
            refusal_category=None,
            input_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            latency_s=latency,
            model=response.model,
            first_token_s=first_token_s,
        )
        return Turn(
            prompt=prompt, completion=completion, replay=_OllamaReplay(response.message.content)
        )


def _ollama_replay(turn: Turn) -> _OllamaReplay:
    if not isinstance(turn.replay, _OllamaReplay):
        raise ValueError(
            "an earlier turn has no Ollama content to replay; "
            "a conversation must be continued by the model that produced it"
        )
    return turn.replay


def replay_turn(backend: Backend, prompt: str, completion: Completion) -> Turn:
    """A saved first answer as a turn its backend can continue (spec D11 §4, ruling R116).

    An Ollama answer is replayed faithfully: its `content`, which is its text, thinking never
    being replayed there (R58). An Anthropic answer is replayed as one text block: the saved
    record keeps no content blocks, so the first answer's thinking is dropped and the
    conversation differs from a live chain (R32); an OpenAI answer likewise goes back as one
    assistant message, its reasoning items dropped (R172), a Gemini answer as one text part,
    its thought parts and signatures dropped (R173), and a Mistral answer as its text, its
    thinking chunks dropped (R174). A fake needs nothing.
    """
    if backend.name == "anthropic":
        return Turn(prompt, completion, replay=[TextBlock(type="text", text=completion.text)])
    if backend.name == "openai":
        from denckring_bench.openai_backend import text_replay

        return Turn(prompt, completion, replay=text_replay(completion.text))
    if backend.name == "gemini":
        from denckring_bench.gemini import text_replay as gemini_text

        return Turn(prompt, completion, replay=gemini_text(completion.text))
    if backend.name == "mistral":
        from denckring_bench.mistral import text_replay as mistral_text

        return Turn(prompt, completion, replay=mistral_text(completion.text))
    if backend.name == "ollama":
        return Turn(prompt, completion, replay=_OllamaReplay(completion.text))
    return Turn(prompt, completion)


def placeholder_turn(backend: Backend, turn: Turn, text: str) -> Turn:
    """`turn` with its answer sent back as `text` alone (spec D11 §5, ruling R125): for an
    answer that was a refusal or had no text, which the next request cannot carry as it came
    (the Messages API refuses an empty assistant turn, and its refusal guidance says not to
    replay a refused one). The recorded completion is kept; only what is replayed changes."""
    if backend.name == "anthropic":
        return Turn(turn.prompt, turn.completion, replay=[TextBlock(type="text", text=text)])
    if backend.name == "openai":
        from denckring_bench.openai_backend import text_replay

        return Turn(turn.prompt, turn.completion, replay=text_replay(text))
    if backend.name == "gemini":
        from denckring_bench.gemini import text_replay as gemini_text

        return Turn(turn.prompt, turn.completion, replay=gemini_text(text))
    if backend.name == "mistral":
        from denckring_bench.mistral import text_replay as mistral_text

        return Turn(turn.prompt, turn.completion, replay=mistral_text(text))
    if backend.name == "ollama":
        return Turn(turn.prompt, turn.completion, replay=_OllamaReplay(text))
    return Turn(turn.prompt, turn.completion)


class FakeModel:
    """Deterministic offline model for tests. A mapping miss raises KeyError.

    In a conversation the answer depends on the latest prompt only; the history and the seed
    are ignored.
    """

    backend = FAKE_BACKEND

    def __init__(self, responses: Callable[[str], str] | Mapping[str, str], id: str = "fake"):
        self.id = id
        self._responses = responses

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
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

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        return Turn(prompt=prompt, completion=self.complete(prompt, params=params))
