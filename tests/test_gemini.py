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
from denckring_bench.gemini import REFUSAL_REASONS, GeminiModel, _GeminiReplay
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

THOUGHT: dict[str, Any] = {"text": "a", "thought": True}
SIGNED: dict[str, Any] = {"text": "c", "thoughtSignature": "sig"}

USAGE: dict[str, Any] = {
    "promptTokenCount": 5,
    "candidatesTokenCount": 20,
    "thoughtsTokenCount": 30,
    "cachedContentTokenCount": 2,
    "totalTokenCount": 55,
}


def _chunk(*parts: dict[str, Any], finish: str | None = None, **extra: Any) -> dict[str, Any]:
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": list(parts)}, "index": 0}
    if finish is not None:
        candidate["finishReason"] = finish
    return {"candidates": [candidate], "modelVersion": "gemini-x-001", "responseId": "r1", **extra}


def _sse(*chunks: dict[str, Any]) -> str:
    """Server-sent events as Gemini streams them: one `data:` line per chunk, no event names
    and no end sentinel."""
    return "".join(f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in chunks)


def _finished(finish: str = "STOP", *parts: dict[str, Any]) -> str:
    return _sse(
        _chunk(THOUGHT, {"text": "b"}),
        _chunk(*(parts or (SIGNED,)), finish=finish, usageMetadata=USAGE),
    )


FINISHED = _finished()
#: An answer with no thoughts: Gemini leaves a zero `thoughtsTokenCount` out.
UNTHOUGHT = _sse(
    _chunk(
        {"text": "c"},
        finish="STOP",
        usageMetadata={"promptTokenCount": 5, "candidatesTokenCount": 1},
    )
)


def _model(
    *bodies: str,
    reasoning: str = "high",
    seen: list[httpx2.Request] | None = None,
    model_id: str = "gemini-x",
) -> GeminiModel:
    queue = list(bodies)
    record = seen if seen is not None else []

    def handler(request: httpx2.Request) -> httpx2.Response:
        record.append(request)
        return httpx2.Response(
            200, content=queue.pop(0).encode(), headers={"x-goog-request-id": "req_h"}
        )

    client = ApiClient(
        "https://generativelanguage.googleapis.com",
        {"x-goog-api-key": "k"},
        transport=httpx2.MockTransport(handler),
        sleep=lambda s: None,
    )
    return GeminiModel(model_id, client=client, reasoning=reasoning)  # type: ignore[arg-type]


def test_the_request_shape() -> None:
    seen: list[httpx2.Request] = []
    _model(FINISHED, seen=seen).complete("p", params=PARAMS, seed=7)
    (request,) = seen
    assert request.method == "POST"
    assert request.url.path == "/v1beta/models/gemini-x:streamGenerateContent"
    assert dict(request.url.params) == {"alt": "sse"}
    assert request.url.host == "generativelanguage.googleapis.com"
    assert request.headers["x-goog-api-key"] == "k"
    assert json.loads(request.content) == {
        "contents": [{"role": "user", "parts": [{"text": "p"}]}],
        "generationConfig": {
            "maxOutputTokens": 32000,
            "seed": 7,
            "thinkingConfig": {"thinkingLevel": "high"},
        },
    }


def test_no_seed_is_sent_without_one() -> None:
    seen: list[httpx2.Request] = []
    _model(FINISHED, seen=seen).complete("p", params=PARAMS)
    assert "seed" not in json.loads(seen[0].content)["generationConfig"]


@pytest.mark.parametrize(
    ("level", "config", "sent"),
    [
        ("off", {"thinkingBudget": 0}, "thinkingBudget=0"),
        ("low", {"thinkingLevel": "low"}, "thinkingLevel=low"),
        ("medium", {"thinkingLevel": "medium"}, "thinkingLevel=medium"),
        ("high", {"thinkingLevel": "high"}, "thinkingLevel=high"),
    ],
)
def test_each_level_is_sent_as_a_thinking_config(
    level: str, config: dict[str, Any], sent: str
) -> None:
    seen: list[httpx2.Request] = []
    model = _model(UNTHOUGHT if level == "off" else FINISHED, reasoning=level, seen=seen)
    model.complete("p", params=PARAMS, seed=1)
    assert json.loads(seen[0].content)["generationConfig"]["thinkingConfig"] == config
    assert model.backend.name == "gemini"
    assert model.backend.seeded is True
    assert model.backend.reasoning_sent == sent


@pytest.mark.parametrize(
    "model_id", ["a/b", "a?b", "a b", "a\tb", "a\nb", "a#b", "", "a%2Fb", "..", ".a", "-a", "a:b"]
)
def test_a_model_id_that_would_alter_the_url_is_refused(model_id: str) -> None:
    # Final review: an allowlist, not a denylist, so an escape or a dot segment cannot pass.
    with pytest.raises(ModelSetupError, match="model id"):
        _model(model_id=model_id)


@pytest.mark.parametrize("model_id", ["gemini-3.5-pro", "gemini_x", "G1"])
def test_a_plain_model_id_is_taken(model_id: str) -> None:
    assert _model(model_id=model_id).id == model_id


def test_a_finished_stream() -> None:
    completion = _model(FINISHED).complete("p", params=PARAMS)
    assert completion.text == "bc"
    assert completion.stop_reason == "end_turn"
    assert completion.refusal_category is None
    assert (completion.input_tokens, completion.output_tokens) == (5, 50)
    assert completion.thinking_tokens == 30
    assert completion.cache_read_tokens == 2
    assert completion.cache_write_tokens is None
    assert completion.model == "gemini-x-001"
    assert completion.request_id == "r1"
    assert completion.retries == 0
    assert completion.first_token_s is not None


def test_usage_is_read_from_the_last_chunk_that_has_it() -> None:
    early = {"promptTokenCount": 5, "candidatesTokenCount": 1}
    body = _sse(_chunk({"text": "b"}, usageMetadata=early), _chunk(SIGNED, finish="STOP"))
    completion = _model(body).complete("p", params=PARAMS)
    assert (completion.input_tokens, completion.output_tokens) == (5, 1)
    later = _sse(
        _chunk({"text": "b"}, usageMetadata=early), _chunk(finish="STOP", usageMetadata=USAGE)
    )
    assert _model(later).complete("p", params=PARAMS).output_tokens == 50


def test_counts_left_out_are_unreported() -> None:
    # Gemini leaves a zero count out of the JSON: no thoughts, nothing cached, no answer tokens.
    usage = {"promptTokenCount": 5, "totalTokenCount": 5}
    completion = _model(_sse(_chunk(finish="MAX_TOKENS", usageMetadata=usage))).complete(
        "p", params=PARAMS
    )
    assert (completion.input_tokens, completion.output_tokens) == (5, 0)
    assert (completion.thinking_tokens, completion.cache_read_tokens) == (None, None)


def test_the_header_request_id_stands_in_without_a_response_id() -> None:
    chunk = _chunk(SIGNED, finish="STOP", usageMetadata=USAGE)
    del chunk["responseId"], chunk["modelVersion"]
    completion = _model(_sse(chunk)).complete("p", params=PARAMS)
    assert (completion.request_id, completion.model) == ("req_h", "gemini-x")


def test_a_truncated_answer_is_max_tokens() -> None:
    completion = _model(_finished("MAX_TOKENS")).complete("p", params=PARAMS)
    assert (completion.stop_reason, completion.text) == ("max_tokens", "bc")


@pytest.mark.parametrize("reason", sorted(REFUSAL_REASONS))
def test_a_refusal_reason_is_a_refusal(reason: str) -> None:
    body = _sse(_chunk(finish=reason, usageMetadata=USAGE))
    completion = _model(body).complete("p", params=PARAMS)
    assert (completion.stop_reason, completion.refusal_category) == ("refusal", reason.lower())
    assert completion.text == ""


def test_the_refusal_reasons() -> None:
    assert (
        frozenset({"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE"})
        == REFUSAL_REASONS
    )


def test_a_candidate_without_content_is_read() -> None:
    chunk = {"candidates": [{"finishReason": "SAFETY", "index": 0}], "usageMetadata": USAGE}
    completion = _model(_sse(chunk)).complete("p", params=PARAMS)
    assert (completion.stop_reason, completion.text) == ("refusal", "")


def test_a_blocked_prompt_is_a_refusal() -> None:
    chunk = {
        "promptFeedback": {"blockReason": "SAFETY", "safetyRatings": []},
        "usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 5},
    }
    completion = _model(_sse(chunk)).complete("p", params=PARAMS)
    assert (completion.stop_reason, completion.refusal_category) == ("refusal", "safety")
    assert (completion.text, completion.input_tokens, completion.output_tokens) == ("", 5, 0)


def test_another_finish_reason_is_a_call_error() -> None:
    with pytest.raises(ModelCallError, match="OTHER"):
        _model(_finished("OTHER")).complete("p", params=PARAMS)


def test_a_stream_without_a_finish_reason_is_a_server_stop() -> None:
    body = _sse(_chunk({"text": "b"}), _chunk({"text": "c"}, usageMetadata=USAGE))
    with pytest.raises(ModelCallError, match=SERVER_STOP):
        _model(body).complete("p", params=PARAMS)
    with pytest.raises(ModelCallError, match=SERVER_STOP):
        _model("").complete("p", params=PARAMS)


def test_an_error_chunk_is_a_call_error() -> None:
    body = _sse(_chunk({"text": "b"}), {"error": {"code": 500, "message": "it broke"}})
    with pytest.raises(ModelCallError, match="it broke"):
        _model(body).complete("p", params=PARAMS)


def _usage(**changes: Any) -> dict[str, Any]:
    return {**USAGE, **changes}


def _one(chunk: dict[str, Any]) -> str:
    return _sse(chunk)


@pytest.mark.parametrize(
    ("body", "what"),
    [
        ("data: [1, 2]\n\n", "chunk is not an object"),
        ("data: {nope\n\n", "{nope"),
        (_one(_chunk(finish="STOP")), "usageMetadata is not an object"),
        (
            _one(_chunk(finish="STOP", usageMetadata={"candidatesTokenCount": 1})),
            "usageMetadata.promptTokenCount",
        ),
        (
            _one(_chunk(finish="STOP", usageMetadata=_usage(promptTokenCount=None))),
            "usageMetadata.promptTokenCount",
        ),
        (
            _one(_chunk(finish="STOP", usageMetadata=_usage(candidatesTokenCount=None))),
            "usageMetadata.candidatesTokenCount",
        ),
        (
            _one(_chunk(finish="STOP", usageMetadata=_usage(thoughtsTokenCount="30"))),
            "usageMetadata.thoughtsTokenCount",
        ),
        (
            _one(_chunk(finish="STOP", usageMetadata=_usage(cachedContentTokenCount=True))),
            "usageMetadata.cachedContentTokenCount",
        ),
        (_one({"candidates": "x", "usageMetadata": USAGE}), "candidates is not a list"),
        (_one({"candidates": ["x"], "usageMetadata": USAGE}), "candidates is not a list"),
        (
            _one({"candidates": [{"content": "x", "finishReason": "STOP"}]}),
            "candidates[0].content is not an object",
        ),
        (
            _one({"candidates": [{"content": {"parts": "x"}, "finishReason": "STOP"}]}),
            "candidates[0].content.parts is not a list",
        ),
        (
            _one({"candidates": [{"content": {"parts": ["x"]}, "finishReason": "STOP"}]}),
            "candidates[0].content.parts is not a list",
        ),
        (
            _one(_chunk({"text": 3}, finish="STOP", usageMetadata=USAGE)),
            "text is not a string",
        ),
        (_one(_chunk(finish=1, usageMetadata=USAGE)), "finishReason is not a string"),  # type: ignore[arg-type]
        (_one({"promptFeedback": "SAFETY"}), "promptFeedback is not an object"),
        (_one({"promptFeedback": {"blockReason": 1}}), "blockReason is not a string"),
    ],
    ids=[
        "chunk-a-list",
        "chunk-not-json",
        "no-usage",
        "no-prompt-tokens",
        "null-prompt-tokens",
        "null-candidates-tokens",
        "thoughts-tokens-a-string",
        "cached-tokens-a-bool",
        "candidates-a-string",
        "candidates-of-strings",
        "content-a-string",
        "parts-a-string",
        "parts-of-strings",
        "text-not-a-string",
        "finish-reason-not-a-string",
        "prompt-feedback-a-string",
        "block-reason-not-a-string",
    ],
)
def test_an_unreadable_payload_is_a_call_error(body: str, what: str) -> None:
    with pytest.raises(ModelCallError, match=r"unreadable Gemini .*" + re.escape(what)):
        _model(body).complete("p", params=PARAMS)


def test_a_setup_status_stops_the_run() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json={"error": {"message": "thinking cannot be disabled"}})

    client = ApiClient(
        "https://generativelanguage.googleapis.com", {}, transport=httpx2.MockTransport(handler)
    )
    with pytest.raises(ModelSetupError, match="cannot be disabled"):
        GeminiModel("gemini-x", client=client, reasoning="off").complete("p", params=PARAMS)


def test_a_later_turn_sends_every_part_back_unchanged() -> None:
    seen: list[httpx2.Request] = []
    model = _model(FINISHED, FINISHED, seen=seen)
    first = model.converse((), "p1", params=PARAMS, seed=3)
    assert isinstance(first.replay, _GeminiReplay)
    model.converse((first,), "p2", params=PARAMS, seed=3)
    assert json.loads(seen[1].content)["contents"] == [
        {"role": "user", "parts": [{"text": "p1"}]},
        {"role": "model", "parts": [THOUGHT, {"text": "b"}, SIGNED]},
        {"role": "user", "parts": [{"text": "p2"}]},
    ]


def test_a_turn_from_another_backend_is_refused() -> None:
    other = Turn("p1", _saved("x"))
    with pytest.raises(ValueError, match="Gemini"):
        _model(FINISHED).converse((other,), "p2", params=PARAMS)


def _saved(text: str) -> Completion:
    return Completion(
        text=text,
        stop_reason="end_turn",
        refusal_category=None,
        input_tokens=1,
        output_tokens=1,
        latency_s=0.0,
        model="gemini-x",
    )


def test_placeholder_and_replayed_turns_send_text_alone() -> None:
    backend = _model().backend
    turn = Turn("p1", _saved(""), replay=_GeminiReplay([THOUGHT]))
    placed = placeholder_turn(backend, turn, "…")
    assert placed.replay == _GeminiReplay([{"text": "…"}])
    assert placed.completion == turn.completion
    replayed = replay_turn(backend, "p1", _saved("an answer"))
    assert replayed.replay == _GeminiReplay([{"text": "an answer"}])


def test_from_env_needs_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ModelSetupError, match=r"GEMINI_API_KEY.*api/google"):
        GeminiModel.from_env("gemini-x", "high")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    model = GeminiModel.from_env("gemini-x", "off")
    assert model.id == "gemini-x"
    assert model.backend.reasoning_sent == "thinkingBudget=0"


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_gemini_needs_a_model() -> None:
    result = CliRunner().invoke(app, ["run", "--seed", "1", "--backend", "gemini"])
    assert result.exit_code == 2, result.output
    assert "--model" in result.output


def test_cli_gemini_without_a_key_stops_before_any_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "1", "--backend", "gemini", "--model", "gemini-x"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 2, result.output
    assert "GEMINI_API_KEY is not set" in result.output
    assert not out.exists()
    assert not (tmp_path / "run.json.jsonl").exists()


def test_cli_gemini_refuses_a_model_id_that_alters_the_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "1", "--backend", "gemini", "--model", "x/../y"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 2, result.output
    assert "model id" in result.output
    assert not (tmp_path / "run.json.jsonl").exists()


def test_cli_gemini_runs_and_records_the_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from denckring_bench import run as run_module
    from denckring_bench.manifest import RunResult

    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    monkeypatch.setattr(run_module, "upstream_source", lambda: None)
    made: list[tuple[str, str]] = []
    seen: list[httpx2.Request] = []

    def from_env(model_id: str, reasoning: str) -> GeminiModel:
        made.append((model_id, reasoning))
        return _model(*[UNTHOUGHT] * 8, reasoning=reasoning, seen=seen)

    monkeypatch.setattr(GeminiModel, "from_env", staticmethod(from_env))
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "1", "--backend", "gemini", "--model", "gemini-x"]
    result = CliRunner().invoke(app, [*args, "--reasoning", "off", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert made == [("gemini-x", "off")]
    assert seen and all(
        isinstance(json.loads(r.content)["generationConfig"]["seed"], int) for r in seen
    )
    manifest = RunResult.load(out).manifest
    assert manifest.backend is not None
    assert manifest.backend.name == "gemini"
    assert manifest.backend.seeded is True
    assert manifest.backend.reasoning_sent == "thinkingBudget=0"
    assert (manifest.sampling.reasoning, manifest.sampling.effort) == ("off", None)


def test_cli_a_fake_run_takes_no_gemini_backend() -> None:
    args = ["run", "--fake", "--seed", "1", "--backend", "gemini", "--model", "gemini-x"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, result.output


def test_a_63_bit_seed_is_sent_reduced_to_an_int32() -> None:
    # Final review: `seed` is an int32; the bench's call seed has 63 bits (`run.call_seed`).
    seen: list[httpx2.Request] = []
    _model(FINISHED, seen=seen).complete("p", params=PARAMS, seed=7465495678954453016)
    sent = json.loads(seen[0].content)["generationConfig"]["seed"]
    assert sent == 7465495678954453016 % 2**31
    assert 0 <= sent < 2**31


def test_a_budget_spent_on_thinking_is_an_empty_truncated_answer() -> None:
    # Final review: thought parts only, then MAX_TOKENS with no answer count, is an empty answer
    # stopped at max_tokens, which the run sends back as the placeholder.
    from denckring_bench.run import _needs_placeholder

    usage = {"promptTokenCount": 5, "thoughtsTokenCount": 32000, "totalTokenCount": 32005}
    body = _sse(_chunk(THOUGHT), _chunk(finish="MAX_TOKENS", usageMetadata=usage))
    turn = _model(body).converse((), "p", params=PARAMS)
    completion = turn.completion
    assert (completion.text, completion.stop_reason) == ("", "max_tokens")
    assert (completion.output_tokens, completion.thinking_tokens) == (32000, 32000)
    assert _needs_placeholder(turn)


def test_a_model_that_thinks_at_off_is_refused() -> None:
    # Smoke test 2026-10-11: gemini-3.8-flash took thinkingBudget 0 and thought 5028 tokens.
    # The level is refused (the run stops, R170), never recorded as off.
    with pytest.raises(ModelSetupError, match="thought 30 tokens at reasoning off"):
        _model(FINISHED, reasoning="off").complete("p", params=PARAMS)
    assert _model(UNTHOUGHT, reasoning="off").complete("p", params=PARAMS).thinking_tokens is None
