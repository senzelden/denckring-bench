from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx2
import pytest
from typer.testing import CliRunner

from denckring_bench import api
from denckring_bench import cli as cli_module
from denckring_bench.api import ApiClient, ServerEvent
from denckring_bench.cli import app
from denckring_bench.fakes import witness_fake
from denckring_bench.models import ModelCallError, ModelSetupError, SamplingParams, Turn


def client(handler: httpx2.MockTransport | object, sleeps: list[float] | None = None) -> ApiClient:
    assert isinstance(handler, httpx2.MockTransport)
    record = sleeps if sleeps is not None else []
    return ApiClient("https://x.test", {"x-key": "k"}, transport=handler, sleep=record.append)


def sse(text: str, **headers: str) -> httpx2.Response:
    return httpx2.Response(200, content=text.encode(), headers=headers)


def one(response: httpx2.Response) -> ApiClient:
    return client(httpx2.MockTransport(lambda request: response))


def test_sse_events_comments_multiline_and_crlf() -> None:
    text = (
        ": keep-alive\r\n"
        'event: a\r\ndata: {"x":1}\r\n\r\n'
        "data: one\ndata: two\n\n"
        "data: [DONE]\n\n"
        "data: last"
    )
    streamed = one(sse(text)).stream("/p", {})
    assert streamed.events == [
        ServerEvent("a", '{"x":1}'),
        ServerEvent(None, "one\ntwo"),
        ServerEvent(None, "[DONE]"),
        ServerEvent(None, "last"),
    ]
    assert streamed.retries == 0
    assert streamed.first_event_s is not None


def test_request_id_is_the_first_header_present() -> None:
    assert one(sse("data: x\n\n", **{"request-id": "r1"})).stream("/p", {}).request_id == "r1"
    assert one(sse("data: x\n\n")).stream("/p", {}).request_id is None


def flaky(*statuses: int, **headers: str) -> tuple[httpx2.MockTransport, list[int]]:
    queue = list(statuses)
    seen: list[int] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        status = queue.pop(0) if queue else 200
        seen.append(status)
        if status == 200:
            return sse("data: ok\n\n")
        return httpx2.Response(status, headers=headers, json={"error": {"message": "busy"}})

    return httpx2.MockTransport(handler), seen


def test_a_503_is_retried_after_a_backoff() -> None:
    sleeps: list[float] = []
    transport, seen = flaky(503)
    streamed = client(transport, sleeps).stream("/p", {})
    assert streamed.retries == 1
    assert seen == [503, 200]
    assert len(sleeps) == 1 and 0.5 <= sleeps[0] <= 1.0


def test_retry_after_seconds_is_honoured_and_capped() -> None:
    sleeps: list[float] = []
    client(flaky(429, **{"retry-after": "3"})[0], sleeps).stream("/p", {})
    assert sleeps == [3.0]
    sleeps = []
    client(flaky(429, **{"retry-after": "9999"})[0], sleeps).stream("/p", {})
    assert sleeps == [api.MAX_WAIT_S]


def test_retry_after_may_be_an_http_date() -> None:
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    sleeps: list[float] = []
    client(flaky(503, **{"retry-after": when})[0], sleeps).stream("/p", {})
    assert 25 <= sleeps[0] <= 30


@pytest.mark.parametrize(
    "code",
    [
        "insufficient_quota",
        "credit_balance_exhausted",
        "x_spend_limit_exceeded",
        "y_usage_limit_exceeded",
    ],
)
def test_a_spent_quota_is_not_retried(code: str) -> None:
    calls: list[int] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(1)
        return httpx2.Response(429, json={"error": {"code": code, "message": "no"}})

    with pytest.raises(ModelCallError, match=code):
        client(httpx2.MockTransport(handler)).stream("/p", {})
    assert len(calls) == 1


def test_a_resource_exhausted_429_is_a_rate_limit() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})

    streamed_calls = [429, 200]

    def handler2(request: httpx2.Request) -> httpx2.Response:
        if streamed_calls.pop(0) == 429:
            return handler(request)
        return sse("data: ok\n\n")

    assert client(httpx2.MockTransport(handler2)).stream("/p", {}).retries == 1


def test_retries_run_out() -> None:
    transport, seen = flaky(*[503] * 7)
    with pytest.raises(ModelCallError, match="503"):
        client(transport).stream("/p", {})
    assert len(seen) == api.MAX_RETRIES + 1


@pytest.mark.parametrize("status", sorted(api.SETUP_STATUS))
def test_a_setup_status_stops_the_run(status: int) -> None:
    transport, seen = flaky(status)
    with pytest.raises(ModelSetupError, match="busy"):
        client(transport).stream("/p", {})
    assert seen == [status]


class _Cut(httpx2.SyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        yield b"data: a\n\n"
        raise httpx2.ReadError("cut")


def test_a_cut_stream_is_a_call_error() -> None:
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, stream=_Cut()))
    with pytest.raises(ModelCallError, match="ReadError"):
        client(transport).stream("/p", {})


def test_require_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("X_KEY", raising=False)
    with pytest.raises(ModelSetupError, match="X_KEY.*pass \\(api/x\\)"):
        api.require_key("X_KEY", "api/x")
    monkeypatch.setenv("X_KEY", "v")
    assert api.require_key("X_KEY", "api/x") == "v"


def test_a_setup_error_stops_the_run_and_keeps_the_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Refusing:
        def __init__(self, plan: object) -> None:
            self._inner = witness_fake(plan)  # type: ignore[arg-type]
            self.id = self._inner.id
            self.backend = self._inner.backend

        def complete(self, prompt: str, *, params: SamplingParams, seed: int | None = None) -> None:
            raise ModelSetupError("bad model")

        def converse(
            self, history: object, prompt: str, *, params: SamplingParams, seed: int | None = None
        ) -> Turn:
            raise ModelSetupError("bad model")

    monkeypatch.setattr(cli_module, "witness_fake", Refusing)
    monkeypatch.setattr(cli_module, "golden_fake", Refusing)
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--limit", "2", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "error:" in result.output and "bad model" in result.output
    assert not out.exists()
    assert (tmp_path / "run.json.jsonl").exists()


def test_a_422_stops_the_run() -> None:
    # R170 (final review): Mistral answers a request it cannot validate with 422.
    transport, seen = flaky(422)
    with pytest.raises(ModelSetupError, match="HTTP 422"):
        client(transport).stream("/p", {})
    assert seen == [422]


@pytest.mark.parametrize("error", [httpx2.ConnectError, httpx2.ConnectTimeout])
def test_a_failed_connection_is_retried_after_a_backoff(error: type[httpx2.HTTPError]) -> None:
    # Final review: nothing was sent, so a refused or timed-out connection is retried as a
    # transient status is.
    sleeps: list[float] = []
    attempts: list[int] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        attempts.append(1)
        if len(attempts) == 1:
            raise error("no route", request=request)  # type: ignore[call-arg]
        return sse("data: ok\n\n")

    streamed = client(httpx2.MockTransport(handler), sleeps).stream("/p", {})
    assert streamed.retries == 1 and len(attempts) == 2
    assert len(sleeps) == 1 and 0.5 <= sleeps[0] <= 1.0


def test_connection_retries_run_out() -> None:
    attempts: list[int] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        attempts.append(1)
        raise httpx2.ConnectError("no route", request=request)

    with pytest.raises(ModelCallError, match="ConnectError.*after 6 retries"):
        client(httpx2.MockTransport(handler)).stream("/p", {})
    assert len(attempts) == api.MAX_RETRIES + 1


def test_a_read_error_before_the_response_is_not_retried() -> None:
    attempts: list[int] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        attempts.append(1)
        raise httpx2.ReadError("reset", request=request)

    with pytest.raises(ModelCallError, match="ReadError"):
        client(httpx2.MockTransport(handler)).stream("/p", {})
    assert len(attempts) == 1
