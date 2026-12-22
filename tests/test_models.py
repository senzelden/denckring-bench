import gzip
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import anthropic
import httpx2 as httpx
import pytest
from anthropic.types import Message

from denckring_bench.lipograms import lipogram_rows
from denckring_bench.lipograms import witness as lipogram_witness
from denckring_bench.manifest import RunResult
from denckring_bench.mint import Instance
from denckring_bench.models import (
    MAX_RETRIES,
    AnthropicModel,
    Completion,
    FakeModel,
    Model,
    ModelCallError,
    SamplingParams,
    Turn,
)
from denckring_bench.prompts import TURN_PLACEHOLDER, render_prompt
from denckring_bench.reasoning import Level
from denckring_bench.run import plan_instances, run
from denckring_bench.turns import turn_instance, turns_rows
from denckring_bench.turns import witness as turns_witness


def _message(content: list[dict[str, Any]], **overrides: Any) -> Message:
    data: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5-20260101",
        "content": content,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }
    data.update(overrides)
    return Message.model_validate(data)


class _Stream:
    """What `messages.stream(...)` returns: a context manager over the final message."""

    def __init__(self, response: Message) -> None:
        self.response = response

    def __enter__(self) -> "_Stream":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def __iter__(self) -> Iterator[str]:
        yield "message_start"

    def get_final_message(self) -> Message:
        return self.response


class _Messages:
    def __init__(self, response: Message) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def stream(self, **kwargs: Any) -> _Stream:
        self.calls.append(kwargs)
        return _Stream(self.response)


class _StubClient:
    def __init__(self, response: Message) -> None:
        self.messages = _Messages(response)


def _model(response: Message, reasoning: Level = "high") -> tuple[AnthropicModel, _Messages]:
    stub = _StubClient(response)
    model = AnthropicModel(client=cast(anthropic.Anthropic, stub), reasoning=reasoning)
    return model, stub.messages


def _text(t: str) -> dict[str, Any]:
    return {"type": "text", "text": t}


def test_request_shape_at_the_default_level() -> None:
    model, messages = _model(_message([_text("hi")]))
    model.complete("Say hi", params=SamplingParams(max_tokens=123))
    (call,) = messages.calls
    assert call["model"] == "claude-sonnet-5-5"
    assert call["messages"] == [{"role": "user", "content": "Say hi"}]
    assert call["max_tokens"] == 123
    assert call["output_config"] == {"effort": "high"} and "thinking" not in call
    assert model.backend.reasoning_sent == "effort=high"
    for forbidden in ("fallbacks", "temperature", "top_p", "stream"):
        assert forbidden not in call


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_a_level_is_sent_as_effort(level: Level) -> None:
    model, messages = _model(_message([_text("hi")]), level)
    model.complete("p", params=SamplingParams())
    assert messages.calls[0]["output_config"] == {"effort": level}
    assert "thinking" not in messages.calls[0] and messages.calls[0]["max_tokens"] == 16000
    assert model.backend.reasoning_sent == f"effort={level}"
    assert model.backend.name == "anthropic" and not model.backend.seeded


def test_off_disables_thinking_and_sends_no_effort() -> None:
    model, messages = _model(_message([_text("hi")]), "off")
    model.complete("p", params=SamplingParams())
    assert messages.calls[0]["thinking"] == {"type": "disabled"}
    assert "output_config" not in messages.calls[0]
    assert model.backend.reasoning_sent == "thinking=disabled"


def test_custom_model_id() -> None:
    stub = _StubClient(_message([_text("x")]))
    model = AnthropicModel("claude-other", client=cast(anthropic.Anthropic, stub))
    assert model.id == "claude-other"
    model.complete("p", params=SamplingParams())
    assert stub.messages.calls[0]["model"] == "claude-other"


def test_text_blocks_concatenated_thinking_ignored() -> None:
    content = [
        {"type": "thinking", "thinking": "secret", "signature": "sig"},
        _text("Hello, "),
        _text("world"),
    ]
    model, _ = _model(_message(content))
    c = model.complete("p", params=SamplingParams())
    assert c.text == "Hello, world"


def test_usage_model_and_stop_reason_copied() -> None:
    model, _ = _model(_message([_text("a")]))
    c = model.complete("p", params=SamplingParams())
    assert (c.input_tokens, c.output_tokens) == (11, 7)
    assert c.model == "claude-sonnet-5-5-20260101"
    assert c.stop_reason == "end_turn"
    assert c.refusal_category is None
    assert c.latency_s >= 0.0


def test_refusal_records_category() -> None:
    msg = _message(
        [],
        stop_reason="refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": "no"},
    )
    model, _ = _model(msg)
    c = model.complete("p", params=SamplingParams())
    assert c.stop_reason == "refusal"
    assert c.refusal_category == "cyber"
    assert c.text == ""


def test_refusal_without_details_has_no_category() -> None:
    model, _ = _model(_message([], stop_reason="refusal"))
    c = model.complete("p", params=SamplingParams())
    assert c.stop_reason == "refusal"
    assert c.refusal_category is None


def test_non_refusal_ignores_stop_details() -> None:
    msg = _message(
        [_text("a")],
        stop_details={"type": "refusal", "category": "cyber", "explanation": None},
    )
    model, _ = _model(msg)
    assert model.complete("p", params=SamplingParams()).refusal_category is None


def test_sdk_errors_propagate() -> None:
    class Boom:
        class messages:  # noqa: N801
            @staticmethod
            def stream(**_: Any) -> _Stream:
                raise RuntimeError("boom")

    model = AnthropicModel(client=cast(anthropic.Anthropic, Boom()))
    with pytest.raises(RuntimeError, match="boom"):
        model.complete("p", params=SamplingParams())


def test_fake_model_mapping_and_miss() -> None:
    fake = FakeModel({"a": "A"})
    c = fake.complete("a", params=SamplingParams())
    assert c == Completion(
        text="A",
        stop_reason="end_turn",
        refusal_category=None,
        input_tokens=0,
        output_tokens=0,
        latency_s=0.0,
        model="fake",
    )
    with pytest.raises(KeyError):
        fake.complete("missing", params=SamplingParams())


def test_fake_model_callable_and_id() -> None:
    fake = FakeModel(lambda p: p.upper(), id="up")
    assert fake.id == "up"
    assert fake.complete("abc", params=SamplingParams()).text == "ABC"
    assert fake.complete("abc", params=SamplingParams()).model == "up"


def test_models_satisfy_protocol() -> None:
    stub = _StubClient(_message([_text("a")]))
    models: list[Model] = [FakeModel({}), AnthropicModel(client=cast(anthropic.Anthropic, stub))]
    assert [m.id for m in models] == ["fake", "claude-sonnet-5-5"]


def test_frozen() -> None:
    with pytest.raises(ValueError):
        SamplingParams().max_tokens = 1


# --- conversations (ruling R32) -------------------------------------------------------------


class _Sequence:
    """A stub `messages` endpoint that answers each call with the next response."""

    def __init__(self, responses: list[Message]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def stream(self, **kwargs: Any) -> _Stream:
        self.calls.append(kwargs)
        return _Stream(self.responses[len(self.calls) - 1])


def _conversing(
    responses: list[Message], reasoning: Level = "high"
) -> tuple[AnthropicModel, _Sequence]:
    messages = _Sequence(responses)
    stub = type("Stub", (), {"messages": messages})()
    return AnthropicModel(client=cast(anthropic.Anthropic, stub), reasoning=reasoning), messages


def _thinking(text: str, signature: str) -> dict[str, Any]:
    return {"type": "thinking", "thinking": text, "signature": signature}


def test_earlier_answers_are_replayed_exactly_as_returned() -> None:
    first = _message([_thinking("", "sig-1"), _text("draft one")])
    second = _message([{"type": "redacted_thinking", "data": "opaque"}, _text("draft two")])
    third = _message([_text("draft three")])
    model, messages = _conversing([first, second, third])
    turn1 = model.converse((), "write", params=SamplingParams())
    turn2 = model.converse([turn1], "fix it", params=SamplingParams())
    turn3 = model.converse([turn1, turn2], "again", params=SamplingParams())
    assert [t.completion.text for t in (turn1, turn2, turn3)] == [
        "draft one",
        "draft two",
        "draft three",
    ]
    last = messages.calls[2]["messages"]
    assert [m["role"] for m in last] == ["user", "assistant", "user", "assistant", "user"]
    assert [last[i]["content"] for i in (0, 2, 4)] == ["write", "fix it", "again"]
    # The very objects the SDK returned, thinking and signatures untouched, not a rebuild.
    assert last[1]["content"] is first.content
    assert last[3]["content"] is second.content
    assert first.content[0].type == "thinking" and first.content[0].signature == "sig-1"


def test_a_turns_conversation_carries_its_four_turn_history() -> None:
    """Spec D11 §5 through the run loop: each turn goes after every earlier prompt and the
    exact content blocks of every earlier answer (thinking and signatures untouched, ruling
    R32); the control is a conversation of its own."""
    rows = turns_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="turns")
    conversation, control = plan
    tasks = [*(turn_instance(conversation, t) for t in range(1, 5)), control]
    responses = [
        _message([_thinking("", f"sig-{i}"), _text(f"```\n{turns_witness(task)}\n```")])
        for i, task in enumerate(tasks)
    ]
    model, messages = _conversing(responses)
    result = run(rows, model, SamplingParams(), lang="en", seed=1, n=1, origin="minted",
                 limit=None, excluded=[], suite="turns")  # fmt: skip
    prompts = [render_prompt(task) for task in tasks]
    sent = [call["messages"] for call in messages.calls]
    assert [len(m) for m in sent] == [1, 3, 5, 7, 1]
    fourth = sent[3]
    assert [m["role"] for m in fourth] == ["user", "assistant"] * 3 + ["user"]
    assert [m["content"] for m in fourth[::2]] == prompts[:4]
    for index, message in enumerate(fourth[1::2]):
        assert message["content"] is responses[index].content
    assert sent[4] == [{"role": "user", "content": prompts[4]}]
    assert result.aggregates.turns is not None
    assert result.aggregates.turns.conversations.pass_at_1 == 1.0


class _Strict(_Sequence):
    """`_Sequence`, refusing as the Messages API does a request with an empty assistant turn."""

    def stream(self, **kwargs: Any) -> _Stream:
        for message in kwargs["messages"]:
            content = message["content"]
            if message["role"] == "assistant" and not any(
                getattr(block, "type", None) == "text" and block.text for block in content
            ):
                raise anthropic.BadRequestError(
                    "messages: assistant content must be non-empty",
                    response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
                    body=None,
                )
        return super().stream(**kwargs)


@pytest.mark.parametrize("refused", [True, False], ids=["refusal", "empty"])
def test_a_refused_or_empty_turn_goes_back_as_the_placeholder(refused: bool) -> None:
    """Ruling R125: a mid-conversation answer with no text (a refusal, or an empty answer) is
    sent back as the fixed placeholder, so the next turn is a well-formed request and the
    conversation runs on (R120); the record keeps the real answer and marks the turn."""
    rows = turns_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="turns")
    conversation, control = plan
    tasks = [*(turn_instance(conversation, t) for t in range(1, 5)), control]
    responses = [_message([_text(f"```\n{turns_witness(task)}\n```")]) for task in tasks]
    responses[1] = (
        _message([], stop_reason="refusal") if refused else _message([_thinking("", "s")])
    )
    messages = _Strict(responses)
    stub = type("Stub", (), {"messages": messages})()
    model = AnthropicModel(client=cast(anthropic.Anthropic, stub))
    result = run(rows, model, SamplingParams(), lang="en", seed=1, n=1, origin="minted",
                 limit=None, excluded=[], suite="turns")  # fmt: skip
    sent = [call["messages"] for call in messages.calls]
    assert [len(m) for m in sent] == [1, 3, 5, 7, 1]
    (placeholder,) = sent[2][3]["content"]
    assert (placeholder.type, placeholder.text) == ("text", TURN_PLACEHOLDER["en"])
    assert sent[3][3]["content"] == sent[2][3]["content"]
    assert sent[2][1]["content"] is responses[0].content
    talk = result.records[0]
    assert talk.placeholder_turns == [2]
    assert talk.later_turns is not None and len(talk.later_turns) == 3
    second = talk.later_turns[0]
    assert second.completion is not None and second.completion.text == ""
    assert second.completion.stop_reason == ("refusal" if refused else "end_turn")
    assert "placeholder_turns" not in result.records[1].model_dump(mode="json")


def test_a_conversation_is_append_only() -> None:
    model, messages = _conversing([_message([_text(str(i))]) for i in range(3)], "low")
    history: list[Turn] = []
    for prompt in ("a", "b", "c"):
        history.append(model.converse(history, prompt, params=SamplingParams()))
    sent = [call["messages"] for call in messages.calls]
    for earlier, later in zip(sent, sent[1:], strict=False):
        assert later[: len(earlier)] == earlier
    assert all(call["output_config"] == {"effort": "low"} for call in messages.calls)


def test_complete_is_a_one_turn_conversation() -> None:
    model, messages = _conversing([_message([_text("hi")])])
    assert model.complete("Say hi", params=SamplingParams()).text == "hi"
    assert messages.calls[0]["messages"] == [{"role": "user", "content": "Say hi"}]


def test_a_turn_from_another_model_cannot_be_replayed() -> None:
    foreign = FakeModel({"p": "x"}).converse((), "p", params=SamplingParams())
    model, messages = _conversing([_message([_text("y")])])
    with pytest.raises(ValueError, match="replay"):
        model.converse([foreign], "q", params=SamplingParams())
    assert messages.calls == []


def test_fake_model_converses_on_the_latest_prompt() -> None:
    fake = FakeModel({"a": "A", "b": "B"})
    first = fake.converse((), "a", params=SamplingParams())
    second = fake.converse([first], "b", params=SamplingParams())
    assert (first.prompt, first.completion.text, second.completion.text) == ("a", "A", "B")


# --- the wire (rulings R32, R53) -------------------------------------------------------------


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _sse_body(message: dict[str, Any]) -> str:
    """`message` as the Messages API streams it: the event sequence of its streaming docs.

    `message_start` carries the message with no content and no stop reason; each block opens
    empty (`content_block_start`), fills by deltas and closes; `message_delta` brings the stop
    reason, any stop details and the cumulative output tokens; `message_stop` ends it.
    """
    usage = message["usage"]
    start: dict[str, Any] = {
        **message,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": usage["input_tokens"], "output_tokens": 1},
    }
    events = [_sse("message_start", {"type": "message_start", "message": start})]
    events.append(_sse("ping", {"type": "ping"}))
    for index, block in enumerate(message["content"]):
        if block["type"] == "thinking":
            empty = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [{"type": "thinking_delta", "thinking": block["thinking"]}]
            deltas.append({"type": "signature_delta", "signature": block["signature"]})
        else:
            empty = {"type": "text", "text": ""}
            text = block["text"]
            half = len(text) // 2  # two deltas, so accumulation is exercised
            deltas = [{"type": "text_delta", "text": part} for part in (text[:half], text[half:])]
        events.append(
            _sse(
                "content_block_start",
                {"type": "content_block_start", "index": index, "content_block": empty},
            )
        )
        for delta in deltas:
            events.append(
                _sse(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": index, "delta": delta},
                )
            )
        events.append(_sse("content_block_stop", {"type": "content_block_stop", "index": index}))
    end: dict[str, Any] = {
        "stop_reason": message["stop_reason"],
        "stop_sequence": message["stop_sequence"],
    }
    if "stop_details" in message:
        end["stop_details"] = message["stop_details"]
    events.append(
        _sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": end,
                "usage": {"output_tokens": usage["output_tokens"]},
            },
        )
    )
    events.append(_sse("message_stop", {"type": "message_stop"}))
    return "".join(events)


def _wire_model(
    handler: Callable[[httpx.Request], httpx.Response],
) -> AnthropicModel:
    """An `AnthropicModel` over the real SDK and a mock transport (no socket is opened)."""
    sdk = anthropic.Anthropic(
        api_key="not-a-real-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    # Only `messages` is borrowed, so the suite's network guard still sees a stub client.
    stub = type("Stub", (), {"messages": sdk.messages})()
    return AnthropicModel(client=cast(anthropic.Anthropic, stub))


def _streaming(returned: list[dict[str, Any]], bodies: list[dict[str, Any]]) -> AnthropicModel:
    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=_sse_body(returned[len(bodies) - 1]),
        )

    return _wire_model(handler)


def _returned(content: list[dict[str, Any]], **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5-20260101",
        "content": content,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 13, "output_tokens": 29},
    }
    data.update(overrides)
    return data


def test_replayed_blocks_reach_the_wire_as_the_api_sent_them() -> None:
    """Through the real SDK, streamed as SSE and serialised back, over a mock transport."""
    returned = [
        _returned([_thinking("I weigh it.", "sig-abc"), _text("```\nfirst\n```")]),
        _returned([_text("second")], id="msg_2"),
    ]
    bodies: list[dict[str, Any]] = []
    model = _streaming(returned, bodies)
    first = model.converse((), "write", params=SamplingParams())
    model.converse([first], "fix", params=SamplingParams())
    assert all(body["stream"] is True for body in bodies)
    assert bodies[1]["messages"] == [
        {"role": "user", "content": "write"},
        {"role": "assistant", "content": returned[0]["content"]},
        {"role": "user", "content": "fix"},
    ]


def test_a_streamed_answer_records_what_the_message_says() -> None:
    returned = [_returned([_thinking("hm", "sig"), _text("Hello, "), _text("world")])]
    bodies: list[dict[str, Any]] = []
    c = _streaming(returned, bodies).complete("p", params=SamplingParams())
    assert (c.text, c.stop_reason, c.refusal_category) == ("Hello, world", "end_turn", None)
    assert (c.input_tokens, c.output_tokens, c.model) == (13, 29, "claude-sonnet-5-5-20260101")
    assert c.latency_s >= 0.0
    assert bodies[0]["output_config"] == {"effort": "high"}


def test_a_streamed_refusal_keeps_its_category() -> None:
    details = {"type": "refusal", "category": "cyber", "explanation": "no"}
    returned = [_returned([], stop_reason="refusal", stop_details=details)]
    c = _streaming(returned, []).complete("p", params=SamplingParams())
    assert (c.text, c.stop_reason, c.refusal_category) == ("", "refusal", "cyber")


def test_any_max_tokens_is_sent() -> None:
    """The SDK refuses a non-streaming request this large client-side (ruling R53)."""
    bodies: list[dict[str, Any]] = []
    model = _streaming([_returned([_text("ok")])], bodies)
    assert model.complete("p", params=SamplingParams(max_tokens=128000)).text == "ok"
    assert bodies[0]["max_tokens"] == 128000


def test_a_stream_cut_mid_body_is_a_model_call_error() -> None:
    def body() -> Iterator[bytes]:
        yield _sse_body(_returned([_text("partial")]))[:200].encode()
        raise httpx.RemoteProtocolError("peer closed connection")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Body(body())
        )

    model = _wire_model(handler)
    with pytest.raises(ModelCallError, match="RemoteProtocolError while streaming") as info:
        model.complete("p", params=SamplingParams())
    assert isinstance(info.value.__cause__, httpx.RemoteProtocolError)


def test_a_connection_error_opening_the_request_stays_the_sdks() -> None:
    """Only a cut after the stream opened is relabelled; the SDK's own connection error (after
    its retries) is still recorded as an `anthropic.APIError` (R54)."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host")

    with pytest.raises(anthropic.APIConnectionError):
        _wire_model(handler).complete("p", params=SamplingParams())


def test_an_api_error_event_is_the_sdks_api_error() -> None:
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}

    def handler(request: httpx.Request) -> httpx.Response:
        text = _sse("error", error)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text)

    with pytest.raises(anthropic.APIError):
        _wire_model(handler).complete("p", params=SamplingParams())


def test_a_stream_that_ends_before_message_delta_is_a_model_call_error() -> None:
    """A body cut cleanly before `message_delta` would otherwise read as a partial answer."""
    full = _sse_body(_returned([_text("hello world")]))
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        text = full[: full.index("event: message_delta")]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text)

    with pytest.raises(ModelCallError, match="before message_delta"):
        _wire_model(handler).complete("p", params=SamplingParams())
    assert len(bodies) == 1


def test_a_body_whose_encoding_breaks_mid_stream_is_a_model_call_error() -> None:
    packed = gzip.compress(_sse_body(_returned([_text("hello world")])).encode())

    def body() -> Iterator[bytes]:
        yield packed[:40]  # a valid gzip start, then a corrupt deflate stream
        yield b"\xff" * 64

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "content-encoding": "gzip"},
            stream=_Body(body()),
        )

    with pytest.raises(ModelCallError, match="DecodingError while streaming") as info:
        _wire_model(handler).complete("p", params=SamplingParams())
    assert isinstance(info.value.__cause__, httpx.DecodingError)


def test_the_default_client_retries_overload_bursts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    client = AnthropicModel()._client
    assert client.max_retries == MAX_RETRIES == 6


class _Body(httpx.SyncByteStream):
    def __init__(self, chunks: Iterator[bytes]) -> None:
        self.chunks = chunks

    def __iter__(self) -> Iterator[bytes]:
        return self.chunks


def test_a_seed_never_reaches_the_anthropic_request() -> None:
    """The Messages API takes no seed; the backend says so and the manifest records none."""
    model, messages = _model(_message([_text("hi")]))
    model.complete("p", params=SamplingParams(), seed=7)
    model.converse((), "p", params=SamplingParams(), seed=7)
    assert all("seed" not in call and "metadata" not in call for call in messages.calls)
    assert model.backend.name == "anthropic" and not model.backend.seeded


def test_a_replayed_answer_with_no_text_goes_back_as_the_placeholder(tmp_path: Path) -> None:
    """Ruling R135: replaying (R116) an Anthropic first answer with no text sends it back as the
    turns placeholder (R125), so its format repair is a request the Messages API takes; the
    stub refuses an empty assistant turn with a 400 as the API does."""
    rows = lipogram_rows("en")[0]
    (task,) = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="lipograms")[:1]
    assert isinstance(task, Instance)
    settings: dict[str, Any] = dict(
        lang="en", seed=1, n=1, origin="minted", limit=1, excluded=[], suite="lipograms"
    )
    source, _ = _conversing([_message([_thinking("", "s")])])
    saved = run(rows, source, SamplingParams(), **settings)
    path = tmp_path / "source.json"
    saved.write(path)
    assert saved.records[0].completion is not None and saved.records[0].completion.text == ""
    repaired = _message([_text(f"```\n{lipogram_witness(task)}\n```")])
    messages = _Strict([repaired])
    stub = type("Stub", (), {"messages": messages})()
    model = AnthropicModel(client=cast(anthropic.Anthropic, stub))
    result = run(rows, model, SamplingParams(), **settings, repair_rounds=1,
                 first_answers=RunResult.load(path))  # fmt: skip
    (sent,) = [call["messages"] for call in messages.calls]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    (placeholder,) = sent[1]["content"]
    assert (placeholder.type, placeholder.text) == ("text", TURN_PLACEHOLDER["en"])
    record = result.records[0]
    assert record.completion == saved.records[0].completion  # the record keeps the real answer
    (repair,) = record.repairs
    assert repair.error is None and repair.reports is not None
    assert result.aggregates.repair_at_k_strict == [0.0, 1.0]


def _refusing(status: int, message: str) -> AnthropicModel:
    """An `AnthropicModel` whose every request the API answers with `status`."""
    error = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    return _wire_model(lambda request: httpx.Response(status, json=error))


#: Anthropic's 400 for a model that takes no `thinking: disabled` (Opus and Sonnet 5.5, R167).
THINKING_REFUSED = "thinking.type: 'disabled' is not supported for this model"
CREDIT_REFUSED = (
    "Your credit balance is too low to access the Anthropic API. "
    "Please go to Plans & Billing to upgrade or purchase credits."
)


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_a_refused_request_is_a_setup_error(status: int) -> None:
    # R167, R170 (final review): a level the model does not take, a wrong model id or a bad key
    # is the same for every call, so the run stops.
    from denckring_bench.models import ModelSetupError

    with pytest.raises(ModelSetupError, match=f"HTTP {status}.*not supported"):
        _refusing(status, THINKING_REFUSED).complete("p", params=SamplingParams())


def test_a_credit_balance_400_stays_a_recorded_error() -> None:
    # R171: a spent credit balance is recorded per instance, as an exhausted quota is.
    with pytest.raises(anthropic.BadRequestError, match="credit balance"):
        _refusing(400, CREDIT_REFUSED).complete("p", params=SamplingParams())
    rows = lipogram_rows("en")[0]
    result = run(rows, _refusing(400, CREDIT_REFUSED), SamplingParams(), lang="en", seed=1,
                 n=1, origin="minted", limit=2, excluded=[], suite="lipograms")  # fmt: skip
    assert [r.error is not None and "credit balance" in r.error for r in result.records] == [
        True,
        True,
    ]


def test_cli_a_refused_level_stops_the_run_and_keeps_the_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from denckring_bench import cli as cli_module
    from denckring_bench.cli import app

    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    monkeypatch.setattr(
        cli_module, "AnthropicModel", lambda *a, **k: _refusing(400, THINKING_REFUSED)
    )
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "2", "--reasoning", "off", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "HTTP 400" in result.output and "not supported" in result.output
    assert not out.exists()
    assert (tmp_path / "run.json.jsonl").exists()
