"""Per-call accounting on the Anthropic and Ollama backends (ruling R175)."""

import json
from datetime import datetime
from typing import Any, cast

import anthropic
from test_manifest import FIXED, _fake_run
from test_models import _message, _StubClient, _text
from test_ollama import Server, _chat, _model

from denckring_bench.models import AnthropicModel, Completion, SamplingParams

OLD_KEYS = {
    "text",
    "stop_reason",
    "refusal_category",
    "input_tokens",
    "output_tokens",
    "latency_s",
    "model",
}


def test_anthropic_reports_thinking_cache_request_id_and_first_token() -> None:
    message = _message(
        [_text("hi")],
        usage={
            "input_tokens": 11,
            "output_tokens": 7,
            "cache_read_input_tokens": 50,
            "cache_creation_input_tokens": 7,
            "output_tokens_details": {"thinking_tokens": 1200},
        },
    )
    message._request_id = "req_1"
    stub = _StubClient(message)
    model = AnthropicModel(client=cast(anthropic.Anthropic, stub))
    c = model.complete("p", params=SamplingParams())
    assert (c.thinking_tokens, c.cache_read_tokens, c.cache_write_tokens) == (1200, 50, 7)
    assert c.request_id == "req_1" and c.retries is None
    assert c.first_token_s is not None and 0 <= c.first_token_s <= c.latency_s


def test_anthropic_without_details_or_request_id_gives_none() -> None:
    model = AnthropicModel(client=cast(anthropic.Anthropic, _StubClient(_message([_text("hi")]))))
    c = model.complete("p", params=SamplingParams())
    assert c.thinking_tokens is None and c.request_id is None
    assert c.cache_read_tokens is None and c.cache_write_tokens is None


def test_ollama_reports_time_to_first_token_only() -> None:
    server = Server([_chat()])
    c = _model(server).complete("p", params=SamplingParams(max_tokens=64), seed=1)
    assert c.first_token_s is not None and 0 <= c.first_token_s <= c.latency_s
    assert c.thinking_tokens is None and c.request_id is None and c.retries is None
    assert c.cache_read_tokens is None and c.cache_write_tokens is None


def test_a_completion_without_accounting_dumps_the_old_key_set() -> None:
    c = Completion(
        text="t",
        stop_reason="end_turn",
        refusal_category=None,
        input_tokens=1,
        output_tokens=2,
        latency_s=0.5,
        model="m",
    )
    assert set(json.loads(c.model_dump_json())) == OLD_KEYS
    assert set(c.model_dump(mode="json")) == OLD_KEYS
    full = c.model_copy(update={"thinking_tokens": 3, "retries": 0})
    assert {"thinking_tokens", "retries"} <= set(json.loads(full.model_dump_json()))
    assert "request_id" not in json.loads(full.model_dump_json())


def test_a_fake_run_records_finished_at_after_started_at() -> None:
    manifest = _fake_run().manifest
    assert manifest.finished_at is not None
    assert datetime.fromisoformat(manifest.finished_at) >= datetime.fromisoformat(
        manifest.started_at
    )
    assert manifest.finished_at.endswith("+00:00") and FIXED.tzinfo is not None


def test_a_manifest_without_finished_at_omits_it() -> None:
    data: dict[str, Any] = json.loads(
        _fake_run().manifest.model_copy(update={"finished_at": None}).model_dump_json()
    )
    assert "finished_at" not in data
