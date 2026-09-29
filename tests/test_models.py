from typing import Any, cast

import anthropic
import pytest
from anthropic.types import Message

from denckring_bench.models import (
    AnthropicModel,
    Completion,
    FakeModel,
    Model,
    SamplingParams,
)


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


class _Messages:
    def __init__(self, response: Message) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        return self.response


class _StubClient:
    def __init__(self, response: Message) -> None:
        self.messages = _Messages(response)


def _model(response: Message) -> tuple[AnthropicModel, _Messages]:
    stub = _StubClient(response)
    model = AnthropicModel(client=cast(anthropic.Anthropic, stub))
    return model, stub.messages


def _text(t: str) -> dict[str, Any]:
    return {"type": "text", "text": t}


def test_request_shape_without_effort() -> None:
    model, messages = _model(_message([_text("hi")]))
    model.complete("Say hi", params=SamplingParams(max_tokens=123))
    (call,) = messages.calls
    assert call["model"] == "claude-sonnet-5-5"
    assert call["messages"] == [{"role": "user", "content": "Say hi"}]
    assert call["max_tokens"] == 123
    assert "output_config" not in call
    for forbidden in ("fallbacks", "temperature", "top_p", "stream"):
        assert forbidden not in call


def test_effort_sent_when_set() -> None:
    model, messages = _model(_message([_text("hi")]))
    model.complete("p", params=SamplingParams(effort="high"))
    assert messages.calls[0]["output_config"] == {"effort": "high"}
    assert messages.calls[0]["max_tokens"] == 16000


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
            def create(**_: Any) -> Message:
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
