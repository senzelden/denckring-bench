import json
import re
from pathlib import Path
from typing import Any

import httpx2
import pytest
from typer.testing import CliRunner

from denckring_bench import cli as cli_module
from denckring_bench.api import ApiClient
from denckring_bench.cli import app
from denckring_bench.models import (
    API_BACKENDS,
    SERVER_STOP,
    Completion,
    ModelCallError,
    ModelSetupError,
    SamplingParams,
    Turn,
    placeholder_turn,
    replay_turn,
)
from denckring_bench.openai_backend import EFFORT, OpenAIModel, _OpenAIReplay

PARAMS = SamplingParams(max_tokens=32000, reasoning="low")

REASONING_ITEM: dict[str, Any] = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "encrypted_content": "gAAAA-opaque",
}


def _message(*parts: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": list(parts),
    }


def _text(text: str) -> dict[str, Any]:
    return {"type": "output_text", "text": text, "annotations": []}


USAGE: dict[str, Any] = {
    "input_tokens": 10,
    "output_tokens": 90,
    "output_tokens_details": {"reasoning_tokens": 60},
    "input_tokens_details": {"cached_tokens": 4},
}


def _response(status: str, output: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "model": "gpt-x-2026-09-01",
        "status": status,
        "output": output,
        "usage": USAGE,
        **extra,
    }


def _sse(*events: tuple[str, dict[str, Any]]) -> str:
    """Server-sent events as the Responses API streams them: the name in the `event:` line
    and again as the JSON `type`."""
    return "".join(
        f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n" for name, data in events
    )


def _model(
    *bodies: str, reasoning: str = "low", seen: list[httpx2.Request] | None = None
) -> OpenAIModel:
    queue = list(bodies)
    record = seen if seen is not None else []

    def handler(request: httpx2.Request) -> httpx2.Response:
        record.append(request)
        return httpx2.Response(
            200, content=queue.pop(0).encode(), headers={"x-request-id": "req_h"}
        )

    client = ApiClient(
        "https://api.openai.com",
        {"Authorization": "Bearer k"},
        transport=httpx2.MockTransport(handler),
        sleep=lambda s: None,
    )
    return OpenAIModel("gpt-x", client=client, reasoning=reasoning)  # type: ignore[arg-type]


def _completed(*output: dict[str, Any]) -> str:
    return _sse(
        ("response.created", {"response": {"id": "resp_1", "status": "in_progress"}}),
        ("response.output_text.delta", {"delta": "Hel"}),
        ("response.output_text.delta", {"delta": "lo"}),
        ("response.completed", {"response": _response("completed", list(output))}),
    )


COMPLETED = _completed(REASONING_ITEM, _message(_text("Hello")))


def test_the_request_shape() -> None:
    seen: list[httpx2.Request] = []
    _model(COMPLETED, seen=seen).complete("p", params=PARAMS, seed=7)
    (request,) = seen
    assert request.method == "POST"
    assert request.url.path == "/v1/responses"
    assert request.headers["authorization"] == "Bearer k"
    body = json.loads(request.content)
    assert body == {
        "model": "gpt-x",
        "stream": True,
        "store": False,
        "max_output_tokens": 32000,
        "reasoning": {"effort": "low"},
        "include": ["reasoning.encrypted_content"],
        "input": [{"role": "user", "content": "p"}],
    }


@pytest.mark.parametrize("level", ["off", "low", "medium", "high"])
def test_each_level_is_sent_as_an_effort(level: str) -> None:
    seen: list[httpx2.Request] = []
    model = _model(COMPLETED, reasoning=level, seen=seen)
    model.complete("p", params=PARAMS)
    sent = EFFORT[level]  # type: ignore[index]
    assert json.loads(seen[0].content)["reasoning"] == {"effort": sent}
    assert model.backend.name == "openai"
    assert model.backend.seeded is False
    assert model.backend.reasoning_sent == f"effort={sent}"
    assert EFFORT["off"] == "none"


def test_a_completed_stream() -> None:
    completion = _model(COMPLETED).complete("p", params=PARAMS)
    assert completion.text == "Hello"
    assert completion.stop_reason == "end_turn"
    assert completion.refusal_category is None
    assert (completion.input_tokens, completion.output_tokens) == (10, 90)
    assert completion.thinking_tokens == 60
    assert completion.cache_read_tokens == 4
    assert completion.cache_write_tokens is None
    assert completion.model == "gpt-x-2026-09-01"
    assert completion.request_id == "resp_1"
    assert completion.retries == 0
    assert completion.first_token_s is not None


def test_the_text_is_the_output_not_the_deltas() -> None:
    body = _completed(_message(_text("Hel"), _text("lo!")))
    assert _model(body).complete("p", params=PARAMS).text == "Hello!"


def test_deltas_stand_in_when_the_response_carries_no_output() -> None:
    body = _completed()
    assert _model(body).complete("p", params=PARAMS).text == "Hello"


def _incomplete(reason: str, *output: dict[str, Any]) -> str:
    response = _response("incomplete", list(output), incomplete_details={"reason": reason})
    return _sse(("response.incomplete", {"response": response}))


def test_a_truncated_answer_is_max_tokens() -> None:
    completion = _model(_incomplete("max_output_tokens", REASONING_ITEM)).complete(
        "p", params=PARAMS
    )
    assert (completion.stop_reason, completion.text) == ("max_tokens", "")
    partial = _incomplete("max_output_tokens", _message(_text("Half")))
    assert _model(partial).complete("p", params=PARAMS).text == "Half"


def test_a_content_filter_is_a_refusal() -> None:
    completion = _model(_incomplete("content_filter")).complete("p", params=PARAMS)
    assert (completion.stop_reason, completion.refusal_category) == ("refusal", "content_filter")


def test_another_incomplete_reason_is_a_call_error() -> None:
    with pytest.raises(ModelCallError, match="max_messages"):
        _model(_incomplete("max_messages")).complete("p", params=PARAMS)


def test_a_refusal_part_is_a_refusal() -> None:
    refused = _message({"type": "refusal", "refusal": "I can't help with that."})
    body = _sse(("response.completed", {"response": _response("completed", [refused])}))
    completion = _model(body).complete("p", params=PARAMS)
    assert (completion.stop_reason, completion.refusal_category) == ("refusal", "refusal")
    assert completion.text == ""


def test_a_failed_response_is_a_call_error() -> None:
    failed = _response("failed", [], error={"code": "server_error", "message": "it broke"})
    with pytest.raises(ModelCallError, match="it broke"):
        _model(_sse(("response.failed", {"response": failed}))).complete("p", params=PARAMS)


def test_an_error_event_is_a_call_error() -> None:
    body = _sse(("error", {"code": "x", "message": "bad thing", "param": None}))
    with pytest.raises(ModelCallError, match="bad thing"):
        _model(body).complete("p", params=PARAMS)


def _terminal(kind: str, **changes: Any) -> str:
    response = {**_response(kind.removeprefix("response."), [_message(_text("x"))]), **changes}
    return _sse((kind, {"response": response}))


@pytest.mark.parametrize(
    ("body", "what"),
    [
        (_terminal("response.completed", usage={"output_tokens": 9}), "usage.input_tokens"),
        (
            _terminal("response.completed", usage={**USAGE, "input_tokens": None}),
            "usage.input_tokens",
        ),
        (_terminal("response.completed", usage=None), "response.usage"),
        (_terminal("response.completed", output="text"), "response.output"),
        (_terminal("response.completed", output=["text"]), "response.output"),
        (
            _terminal("response.completed", output=[{"type": "message", "content": "x"}]),
            "response.output[0].content",
        ),
        (
            _terminal("response.completed", output=[_message({"type": "output_text"})]),
            "output_text without a string text",
        ),
        (
            _terminal("response.incomplete", incomplete_details="max_output_tokens"),
            "response.incomplete_details",
        ),
        (_sse(("response.completed", {"response": "done"})), "response is not an object"),
        (
            _sse(("response.output_text.delta", {"delta": 3})) + _terminal("response.completed"),
            "delta is not a string",
        ),
    ],
    ids=[
        "no-input-tokens",
        "null-input-tokens",
        "no-usage",
        "output-not-a-list",
        "output-of-strings",
        "content-not-a-list",
        "text-missing",
        "incomplete-details-a-string",
        "response-a-string",
        "delta-not-a-string",
    ],
)
def test_an_unreadable_payload_is_a_call_error(body: str, what: str) -> None:
    with pytest.raises(ModelCallError, match=r"unreadable OpenAI .*" + re.escape(what)):
        _model(body).complete("p", params=PARAMS)


def test_a_failed_response_with_a_string_error_is_a_call_error() -> None:
    body = _terminal("response.failed", error="it broke")
    with pytest.raises(ModelCallError, match="it broke"):
        _model(body).complete("p", params=PARAMS)


def test_an_unhashable_event_type_is_not_terminal() -> None:
    body = "data: " + json.dumps({"type": ["x"]}) + "\n\n"
    with pytest.raises(ModelCallError, match=SERVER_STOP):
        _model(body).complete("p", params=PARAMS)


def test_a_stream_without_a_terminal_event_is_a_server_stop() -> None:
    body = _sse(("response.output_text.delta", {"delta": "Hel"}))
    with pytest.raises(ModelCallError, match=SERVER_STOP):
        _model(body).complete("p", params=PARAMS)


def test_a_setup_status_stops_the_run() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json={"error": {"message": "effort none not supported"}})

    client = ApiClient("https://api.openai.com", {}, transport=httpx2.MockTransport(handler))
    with pytest.raises(ModelSetupError, match="effort none"):
        OpenAIModel("gpt-x", client=client, reasoning="off").complete("p", params=PARAMS)


def test_a_later_turn_sends_every_output_item_back_unchanged() -> None:
    seen: list[httpx2.Request] = []
    model = _model(COMPLETED, COMPLETED, seen=seen)
    first = model.converse((), "p1", params=PARAMS)
    assert isinstance(first.replay, _OpenAIReplay)
    model.converse((first,), "p2", params=PARAMS)
    assert json.loads(seen[1].content)["input"] == [
        {"role": "user", "content": "p1"},
        REASONING_ITEM,
        _message(_text("Hello")),
        {"role": "user", "content": "p2"},
    ]


def test_a_turn_from_another_backend_is_refused() -> None:
    other = Turn("p1", _saved("x"))
    with pytest.raises(ValueError, match="OpenAI"):
        _model(COMPLETED).converse((other,), "p2", params=PARAMS)


def _saved(text: str) -> Completion:
    return Completion(
        text=text,
        stop_reason="end_turn",
        refusal_category=None,
        input_tokens=1,
        output_tokens=1,
        latency_s=0.0,
        model="gpt-x",
    )


def test_placeholder_and_replayed_turns_send_text_alone() -> None:
    backend = _model().backend
    turn = Turn("p1", _saved(""), replay=_OpenAIReplay([REASONING_ITEM]))
    placed = placeholder_turn(backend, turn, "…")
    assert placed.replay == _OpenAIReplay([{"role": "assistant", "content": "…"}])
    assert placed.completion == turn.completion
    replayed = replay_turn(backend, "p1", _saved("an answer"))
    assert replayed.replay == _OpenAIReplay([{"role": "assistant", "content": "an answer"}])


def test_the_api_backends() -> None:
    assert frozenset({"anthropic", "openai", "gemini", "mistral"}) == API_BACKENDS


def test_from_env_needs_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelSetupError, match=r"OPENAI_API_KEY.*api/openai"):
        OpenAIModel.from_env("gpt-x", "high")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    model = OpenAIModel.from_env("gpt-x", "high")
    assert model.id == "gpt-x"
    assert model.backend.reasoning_sent == "effort=high"


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_openai_needs_a_model() -> None:
    result = CliRunner().invoke(app, ["run", "--seed", "1", "--backend", "openai"])
    assert result.exit_code == 2, result.output
    assert "--model" in result.output


def test_cli_openai_without_a_key_stops_before_any_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "1", "--backend", "openai", "--model", "gpt-x"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 2, result.output
    assert "OPENAI_API_KEY is not set" in result.output
    assert not out.exists()
    assert not (tmp_path / "run.json.jsonl").exists()


def test_cli_openai_runs_and_records_the_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from denckring_bench import run as run_module
    from denckring_bench.manifest import RunResult

    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    monkeypatch.setattr(run_module, "upstream_source", lambda: None)
    made: list[tuple[str, str]] = []

    def from_env(model_id: str, reasoning: str) -> OpenAIModel:
        made.append((model_id, reasoning))
        bodies = [COMPLETED] * 8
        return _model(*bodies, reasoning=reasoning)

    monkeypatch.setattr(OpenAIModel, "from_env", staticmethod(from_env))
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "1", "--backend", "openai", "--model", "gpt-x"]
    result = CliRunner().invoke(app, [*args, "--reasoning", "medium", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert made == [("gpt-x", "medium")]
    manifest = RunResult.load(out).manifest
    assert manifest.backend is not None
    assert manifest.backend.name == "openai"
    assert manifest.backend.reasoning_sent == "effort=medium"
    # `effort` is Anthropic's setting (protocol 1 reads it there); an OpenAI run records none.
    assert (manifest.sampling.reasoning, manifest.sampling.effort) == ("medium", None)


def test_cli_a_fake_run_takes_no_openai_backend() -> None:
    args = ["run", "--fake", "--seed", "1", "--backend", "openai", "--model", "gpt-x"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, result.output


def test_an_invalid_prompt_400_is_a_call_error() -> None:
    # Final review: OpenAI's `invalid_prompt` judges one prompt (its usage policy), not the
    # request's shape, so it is this instance's recorded error and is not retried.
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        error = {"message": "flagged", "type": "invalid_request_error", "code": "invalid_prompt"}
        return httpx2.Response(400, json={"error": error})

    client = ApiClient("https://api.openai.com", {}, transport=httpx2.MockTransport(handler))
    with pytest.raises(ModelCallError, match="invalid_prompt.*flagged") as info:
        OpenAIModel("gpt-x", client=client).complete("p", params=PARAMS)
    assert not isinstance(info.value, ModelSetupError)
    assert len(calls) == 1


def test_a_budget_spent_on_thinking_is_an_empty_truncated_answer() -> None:
    # Final review: a stream that ends truncated with reasoning items only, no text and no
    # deltas, is an empty answer stopped at max_tokens, which the run sends back as the
    # placeholder.
    from denckring_bench.run import _needs_placeholder

    turn = _model(_incomplete("max_output_tokens", REASONING_ITEM)).converse((), "p", params=PARAMS)
    assert (turn.completion.text, turn.completion.stop_reason) == ("", "max_tokens")
    assert turn.completion.thinking_tokens == 60
    assert _needs_placeholder(turn)


def test_cli_two_levels_of_one_model_pool_to_two_subjects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # R177 (final review): runs of one model and suite at two levels are two subjects,
    # `model@high` and `model@low`, each pooled and reported on its own.
    from denckring_bench import run as run_module

    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    monkeypatch.setattr(run_module, "upstream_source", lambda: None)

    def from_env(model_id: str, reasoning: str) -> OpenAIModel:
        return _model(*[COMPLETED] * 8, reasoning=reasoning)

    monkeypatch.setattr(OpenAIModel, "from_env", staticmethod(from_env))
    args = ["run", "--seed", "1", "--limit", "2", "--backend", "openai", "--model", "gpt-x"]
    paths = []
    for level in ("high", "low"):
        out = tmp_path / f"{level}.json"
        result = CliRunner().invoke(app, [*args, "--reasoning", level, "--out", str(out)])
        assert result.exit_code == 0, result.output
        paths.append(str(out))
    pooled = tmp_path / "pooled.json"
    report = CliRunner().invoke(app, ["report", *paths, "--out", str(pooled)])
    assert report.exit_code == 0, report.output
    subjects = [line for line in report.output.splitlines() if line.startswith("model=")]
    assert subjects == ["model=gpt-x@high", "model=gpt-x@low"]
    written = json.loads(pooled.read_text(encoding="utf-8"))
    assert sorted(h["subject"] for h in written["headlines"]) == ["gpt-x@high", "gpt-x@low"]
