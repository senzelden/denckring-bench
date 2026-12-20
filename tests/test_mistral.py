import json
import re
from pathlib import Path
from typing import Any

import httpx2
import pytest
from typer.testing import CliRunner

from denckring_bench import cli as cli_module
from denckring_bench.api import MAX_RETRIES, ApiClient
from denckring_bench.cli import app
from denckring_bench.mistral import MistralModel, _MistralReplay
from denckring_bench.models import (
    SERVER_STOP,
    Completion,
    ModelCallError,
    ModelSetupError,
    SamplingParams,
    Turn,
    placeholder_turn,
    replay_turn,
)

PARAMS = SamplingParams(max_tokens=32000, reasoning="high")

USAGE: dict[str, Any] = {"prompt_tokens": 3, "completion_tokens": 9, "total_tokens": 12}
THINKING: dict[str, Any] = {"type": "thinking", "thinking": [{"type": "text", "text": "t"}]}


def _chunk(content: object = None, *, finish: str | None = None, **extra: Any) -> dict[str, Any]:
    delta: dict[str, Any] = {} if content is None else {"content": content}
    choice: dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": finish}
    return {"id": "cmpl_1", "model": "mistral-x-2610", "choices": [choice], **extra}


def _sse(*chunks: dict[str, Any], done: bool = True) -> str:
    """Server-sent events as Mistral streams them: one `data:` line per chunk, then
    `data: [DONE]`."""
    body = "".join(f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in chunks)
    return body + ("data: [DONE]\r\n\r\n" if done else "")


def _finished(finish: str = "stop") -> str:
    return _sse(
        _chunk([THINKING]),
        _chunk([{"type": "text", "text": "a"}]),
        _chunk("b"),
        _chunk(finish=finish, usage=USAGE),
    )


FINISHED = _finished()
PLAIN = _sse(_chunk("a"), _chunk("b", finish="stop", usage=USAGE))


def _model(
    *bodies: str, reasoning: str = "high", seen: list[httpx2.Request] | None = None
) -> MistralModel:
    queue = list(bodies)
    record = seen if seen is not None else []

    def handler(request: httpx2.Request) -> httpx2.Response:
        record.append(request)
        return httpx2.Response(
            200, content=queue.pop(0).encode(), headers={"x-request-id": "req_h"}
        )

    client = ApiClient(
        "https://api.mistral.ai",
        {"Authorization": "Bearer k"},
        transport=httpx2.MockTransport(handler),
        sleep=lambda s: None,
    )
    return MistralModel("mistral-x", client=client, reasoning=reasoning)  # type: ignore[arg-type]


def test_the_request_shape() -> None:
    seen: list[httpx2.Request] = []
    _model(FINISHED, seen=seen).complete("p", params=PARAMS, seed=7)
    (request,) = seen
    assert request.method == "POST"
    assert request.url.host == "api.mistral.ai"
    assert request.url.path == "/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer k"
    assert json.loads(request.content) == {
        "model": "mistral-x",
        "messages": [{"role": "user", "content": "p"}],
        "stream": True,
        "max_tokens": 32000,
        "random_seed": 7,
        "reasoning_effort": "high",
    }


def test_no_seed_is_sent_without_one() -> None:
    seen: list[httpx2.Request] = []
    _model(FINISHED, seen=seen).complete("p", params=PARAMS)
    assert "random_seed" not in json.loads(seen[0].content)


@pytest.mark.parametrize(
    ("level", "effort"), [("off", "none"), ("low", "low"), ("medium", "medium"), ("high", "high")]
)
def test_each_level_is_sent_as_a_reasoning_effort(level: str, effort: str) -> None:
    seen: list[httpx2.Request] = []
    model = _model(PLAIN if level == "off" else FINISHED, reasoning=level, seen=seen)
    model.complete("p", params=PARAMS, seed=1)
    assert json.loads(seen[0].content)["reasoning_effort"] == effort
    assert model.backend.name == "mistral"
    assert model.backend.seeded is True
    assert model.backend.reasoning_sent == f"reasoning_effort={effort}"


def test_a_finished_stream() -> None:
    completion = _model(FINISHED).complete("p", params=PARAMS)
    assert completion.text == "ab"
    assert completion.stop_reason == "end_turn"
    assert completion.refusal_category is None
    assert (completion.input_tokens, completion.output_tokens) == (3, 9)
    assert completion.thinking_tokens is None
    assert completion.cache_read_tokens is None
    assert completion.model == "mistral-x-2610"
    assert completion.request_id == "cmpl_1"
    assert completion.retries == 0
    assert completion.first_token_s is not None


def test_usage_may_come_with_the_last_content_and_is_read_from_the_last_chunk_with_it() -> None:
    early = {"prompt_tokens": 3, "completion_tokens": 1}
    body = _sse(_chunk("a", usage=early), _chunk("b", finish="stop", usage=USAGE))
    completion = _model(body).complete("p", params=PARAMS)
    assert (completion.text, completion.output_tokens) == ("ab", 9)
    # A `usage: null` on a chunk is no usage.
    body = _sse(_chunk("a", usage=USAGE), _chunk(finish="stop", usage=None))
    assert _model(body).complete("p", params=PARAMS).output_tokens == 9


def test_the_header_request_id_stands_in_without_a_chunk_id() -> None:
    chunk = _chunk("b", finish="stop", usage=USAGE)
    del chunk["id"], chunk["model"]
    completion = _model(_sse(chunk)).complete("p", params=PARAMS)
    assert (completion.request_id, completion.model) == ("req_h", "mistral-x")


@pytest.mark.parametrize("finish", ["length", "model_length"])
def test_a_truncated_answer_is_max_tokens(finish: str) -> None:
    completion = _model(_finished(finish)).complete("p", params=PARAMS)
    assert (completion.stop_reason, completion.text) == ("max_tokens", "ab")


def test_another_finish_reason_is_a_call_error() -> None:
    with pytest.raises(ModelCallError, match="tool_calls"):
        _model(_finished("tool_calls")).complete("p", params=PARAMS)


def test_a_finish_error_is_retried_with_the_same_request() -> None:  # R214
    seen: list[httpx2.Request] = []
    model = _model(_finished("error"), _finished("error"), FINISHED, seen=seen)
    completion = model.complete("p", params=PARAMS, seed=7)
    assert (completion.stop_reason, completion.text, completion.retries) == ("end_turn", "ab", 2)
    assert len(seen) == 3
    assert len({request.content for request in seen}) == 1


def test_a_finish_error_is_retried_with_backoff() -> None:  # R214
    waits: list[float] = []
    queue = [_finished("error"), _finished("error"), FINISHED]

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=queue.pop(0).encode())

    client = ApiClient(
        "https://api.mistral.ai",
        {"Authorization": "Bearer k"},
        transport=httpx2.MockTransport(handler),
        sleep=waits.append,
    )
    MistralModel("mistral-x", client=client).complete("p", params=PARAMS)
    assert len(waits) == 2
    assert 0.5 <= waits[0] <= 1.0 and 1.0 <= waits[1] <= 2.0


def test_a_finish_error_past_the_retries_is_a_labelled_server_stop() -> None:  # R214
    seen: list[httpx2.Request] = []
    bodies = [_finished("error")] * (MAX_RETRIES + 1)
    with pytest.raises(
        ModelCallError, match=f"finished 'error' after {MAX_RETRIES} retries"
    ) as info:
        _model(*bodies, seen=seen).complete("p", params=PARAMS)
    assert len(seen) == MAX_RETRIES + 1
    assert SERVER_STOP in str(info.value)


def test_done_without_a_finish_reason_is_a_call_error() -> None:
    body = _sse(_chunk("a"), _chunk("b", usage=USAGE))
    with pytest.raises(ModelCallError, match="ended without a finish reason") as info:
        _model(body).complete("p", params=PARAMS)
    # Final review: it ended abnormally, so R166's server-stop rate counts it.
    assert SERVER_STOP in str(info.value)


def test_a_stream_without_done_is_a_server_stop() -> None:
    body = _sse(_chunk("a"), _chunk("b", finish="stop", usage=USAGE), done=False)
    with pytest.raises(ModelCallError, match=SERVER_STOP):
        _model(body).complete("p", params=PARAMS)
    with pytest.raises(ModelCallError, match=SERVER_STOP):
        _model("").complete("p", params=PARAMS)


def test_events_after_done_are_not_read() -> None:
    body = PLAIN + "data: {nope\r\n\r\n"
    assert _model(body).complete("p", params=PARAMS).text == "ab"


def _usage(**changes: Any) -> dict[str, Any]:
    return {**USAGE, **changes}


def _one(chunk: dict[str, Any]) -> str:
    return _sse(chunk)


def _choice(choice: object) -> str:
    return _sse({"id": "cmpl_1", "choices": [choice], "usage": USAGE})


@pytest.mark.parametrize(
    ("body", "what"),
    [
        ("data: [1, 2]\n\n", "chunk is not an object"),
        ("data: {nope\n\n", "{nope"),
        (_one(_chunk("a", finish="stop")), "usage is not an object"),
        (_one(_chunk("a", finish="stop", usage="x")), "usage is not an object"),
        (
            _one(_chunk("a", finish="stop", usage={"completion_tokens": 1})),
            "usage.prompt_tokens",
        ),
        (
            _one(_chunk("a", finish="stop", usage=_usage(prompt_tokens=None))),
            "usage.prompt_tokens",
        ),
        (
            _one(_chunk("a", finish="stop", usage=_usage(completion_tokens=None))),
            "usage.completion_tokens",
        ),
        (
            _one(_chunk("a", finish="stop", usage=_usage(completion_tokens="9"))),
            "usage.completion_tokens",
        ),
        (_sse({"choices": "x", "usage": USAGE}), "choices is not a list"),
        (_sse({"choices": ["x"], "usage": USAGE}), "choices is not a list"),
        (_choice({"delta": "x", "finish_reason": "stop"}), "choices[0].delta is not an object"),
        (
            _choice({"delta": {"content": 3}, "finish_reason": "stop"}),
            "choices[0].delta.content is neither a string nor a list of chunks",
        ),
        (
            _choice({"delta": {"content": ["x"]}, "finish_reason": "stop"}),
            "choices[0].delta.content is neither a string nor a list of chunks",
        ),
        (
            _choice({"delta": {"content": [{"type": "image_url"}]}, "finish_reason": "stop"}),
            "chunk type 'image_url'",
        ),
        (
            _choice({"delta": {"content": [{"type": "text", "text": 3}]}, "finish_reason": "stop"}),
            "text is not a string",
        ),
        (
            _choice({"delta": {"content": [{"type": "thinking"}]}, "finish_reason": "stop"}),
            "thinking is not a list",
        ),
        (
            _choice(
                {
                    "delta": {"content": [{"type": "thinking", "thinking": [{"type": "x"}]}]},
                    "finish_reason": "stop",
                }
            ),
            "chunk type 'x'",
        ),
        (
            _choice(
                {
                    "delta": {"content": [{"type": "thinking", "thinking": [{"type": "text"}]}]},
                    "finish_reason": "stop",
                }
            ),
            "text is not a string",
        ),
        (_choice({"delta": {}, "finish_reason": 1}), "finish_reason is not a string"),
    ],
    ids=[
        "chunk-a-list",
        "chunk-not-json",
        "no-usage",
        "usage-a-string",
        "no-prompt-tokens",
        "null-prompt-tokens",
        "null-completion-tokens",
        "completion-tokens-a-string",
        "choices-a-string",
        "choices-of-strings",
        "delta-a-string",
        "content-a-number",
        "content-of-strings",
        "unknown-chunk-type",
        "text-not-a-string",
        "thinking-not-a-list",
        "unknown-thinking-chunk-type",
        "thinking-text-not-a-string",
        "finish-reason-not-a-string",
    ],
)
def test_an_unreadable_payload_is_a_call_error(body: str, what: str) -> None:
    with pytest.raises(ModelCallError, match=r"unreadable Mistral .*" + re.escape(what)):
        _model(body).complete("p", params=PARAMS)


def test_a_setup_status_stops_the_run() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json={"message": "reasoning_effort not supported"})

    client = ApiClient("https://api.mistral.ai", {}, transport=httpx2.MockTransport(handler))
    with pytest.raises(ModelSetupError, match="not supported"):
        MistralModel("mistral-x", client=client, reasoning="off").complete("p", params=PARAMS)


def test_a_later_turn_sends_the_answer_back_with_its_thinking_chunks() -> None:
    seen: list[httpx2.Request] = []
    model = _model(FINISHED, FINISHED, seen=seen)
    first = model.converse((), "p1", params=PARAMS, seed=3)
    assert isinstance(first.replay, _MistralReplay)
    model.converse((first,), "p2", params=PARAMS, seed=3)
    assert json.loads(seen[1].content)["messages"] == [
        {"role": "user", "content": "p1"},
        {"role": "assistant", "content": [THINKING, {"type": "text", "text": "ab"}]},
        {"role": "user", "content": "p2"},
    ]


def test_streamed_chunks_are_merged() -> None:
    # As Mistral streams: thinking pieces, a transition delta closing the thinking with the first
    # text, then plain strings.
    body = _sse(
        _chunk([{"type": "thinking", "thinking": [{"type": "text", "text": "t1"}]}]),
        _chunk([{"type": "thinking", "thinking": [{"type": "text", "text": "t2"}]}]),
        _chunk(
            [
                {"type": "thinking", "thinking": [{"type": "text", "text": "t3"}], "closed": True},
                {"type": "text", "text": "a"},
            ]
        ),
        _chunk("b"),
        _chunk("c", finish="stop", usage=USAGE),
    )
    turn = _model(body).converse((), "p", params=PARAMS)
    assert turn.completion.text == "abc"
    assert turn.replay == _MistralReplay(
        [
            {"type": "thinking", "thinking": [{"type": "text", "text": "t1t2t3"}], "closed": True},
            {"type": "text", "text": "abc"},
        ]
    )


def test_an_answer_without_thinking_is_replayed_as_its_string() -> None:
    seen: list[httpx2.Request] = []
    model = _model(PLAIN, PLAIN, reasoning="off", seen=seen)
    first = model.converse((), "p1", params=PARAMS)
    assert first.replay == _MistralReplay("ab")
    model.converse((first,), "p2", params=PARAMS)
    assert json.loads(seen[1].content)["messages"][1] == {"role": "assistant", "content": "ab"}


def test_a_turn_from_another_backend_is_refused() -> None:
    other = Turn("p1", _saved("x"))
    with pytest.raises(ValueError, match="Mistral"):
        _model(FINISHED).converse((other,), "p2", params=PARAMS)


def _saved(text: str) -> Completion:
    return Completion(
        text=text,
        stop_reason="end_turn",
        refusal_category=None,
        input_tokens=1,
        output_tokens=1,
        latency_s=0.0,
        model="mistral-x",
    )


def test_placeholder_and_replayed_turns_send_text_alone() -> None:
    seen: list[httpx2.Request] = []
    model = _model(PLAIN, PLAIN, seen=seen)
    backend = model.backend
    turn = Turn("p1", _saved(""), replay=_MistralReplay([THINKING]))
    placed = placeholder_turn(backend, turn, "…")
    assert placed.replay == _MistralReplay("…")
    assert placed.completion == turn.completion
    replayed = replay_turn(backend, "p1", _saved("an answer"))
    assert replayed.replay == _MistralReplay("an answer")
    model.converse((placed,), "p2", params=PARAMS)
    model.converse((replayed,), "p2", params=PARAMS)
    sent = [json.loads(r.content)["messages"][1] for r in seen]
    assert sent == [
        {"role": "assistant", "content": "…"},
        {"role": "assistant", "content": "an answer"},
    ]


def test_from_env_needs_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(ModelSetupError, match=r"MISTRAL_API_KEY.*api/mistral"):
        MistralModel.from_env("mistral-x", "high")
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    model = MistralModel.from_env("mistral-x", "off")
    assert model.id == "mistral-x"
    assert model.backend.reasoning_sent == "reasoning_effort=none"


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_mistral_needs_a_model() -> None:
    result = CliRunner().invoke(app, ["run", "--seed", "1", "--backend", "mistral"])
    assert result.exit_code == 2, result.output
    assert "--model" in result.output


def test_cli_mistral_without_a_key_stops_before_any_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "1", "--backend", "mistral", "--model", "mistral-x"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 2, result.output
    assert "MISTRAL_API_KEY is not set" in result.output
    assert not out.exists()
    assert not (tmp_path / "run.json.jsonl").exists()


def test_cli_mistral_runs_and_records_the_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from denckring_bench import run as run_module
    from denckring_bench.manifest import RunResult

    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    monkeypatch.setattr(run_module, "upstream_source", lambda: None)
    made: list[tuple[str, str]] = []
    seen: list[httpx2.Request] = []

    def from_env(model_id: str, reasoning: str) -> MistralModel:
        made.append((model_id, reasoning))
        return _model(*[PLAIN] * 8, reasoning=reasoning, seen=seen)

    monkeypatch.setattr(MistralModel, "from_env", staticmethod(from_env))
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "1", "--backend", "mistral", "--model", "mistral-x"]
    result = CliRunner().invoke(app, [*args, "--reasoning", "off", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert made == [("mistral-x", "off")]
    assert seen and all(isinstance(json.loads(r.content)["random_seed"], int) for r in seen)
    manifest = RunResult.load(out).manifest
    assert manifest.backend is not None
    assert manifest.backend.name == "mistral"
    assert manifest.backend.seeded is True
    assert manifest.backend.reasoning_sent == "reasoning_effort=none"
    assert (manifest.sampling.reasoning, manifest.sampling.effort) == ("off", None)


def test_cli_a_fake_run_takes_no_mistral_backend() -> None:
    args = ["run", "--fake", "--seed", "1", "--backend", "mistral", "--model", "mistral-x"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, result.output


def test_a_63_bit_seed_is_sent_reduced_to_an_int32() -> None:
    # Final review: `random_seed` is an int32; the bench's call seed has 63 bits.
    seen: list[httpx2.Request] = []
    _model(FINISHED, seen=seen).complete("p", params=PARAMS, seed=7465495678954453016)
    sent = json.loads(seen[0].content)["random_seed"]
    assert sent == 7465495678954453016 % 2**31
    assert 0 <= sent < 2**31


def test_a_budget_spent_on_thinking_is_an_empty_truncated_answer() -> None:
    # Final review: thinking chunks only, then `length`, is an empty answer stopped at
    # max_tokens, which the run sends back as the placeholder.
    from denckring_bench.run import _needs_placeholder

    body = _sse(_chunk([THINKING]), _chunk(finish="length", usage=USAGE))
    turn = _model(body).converse((), "p", params=PARAMS)
    assert (turn.completion.text, turn.completion.stop_reason) == ("", "max_tokens")
    assert _needs_placeholder(turn)


def test_a_model_that_thinks_at_off_is_refused() -> None:
    # Smoke test 2026-10-11 (the Gemini case): a level the model ignores is refused, R170.
    with pytest.raises(ModelSetupError, match="sent thinking at reasoning off"):
        _model(FINISHED, reasoning="off").complete("p", params=PARAMS)
    assert _model(PLAIN, reasoning="off").complete("p", params=PARAMS).text == "ab"


def test_cached_prompt_tokens_are_read() -> None:
    # Smoke test 2026-10-11: Mistral reports `usage.prompt_tokens_details.cached_tokens`.
    usage = {**USAGE, "prompt_tokens_details": {"cached_tokens": 2}}
    body = _sse(_chunk("a", finish="stop", usage=usage))
    assert _model(body).complete("p", params=PARAMS).cache_read_tokens == 2
    empty = {**USAGE, "prompt_tokens_details": {}}
    body = _sse(_chunk("a", finish="stop", usage=empty))
    assert _model(body).complete("p", params=PARAMS).cache_read_tokens is None
