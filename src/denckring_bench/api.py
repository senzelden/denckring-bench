"""One streaming HTTP client for the provider APIs (R170, R171).

Server-sent events over `httpx2`, as `OllamaClient` does for NDJSON. A transient status is
retried with backoff; a status that means the request or the key is wrong is a
`ModelSetupError` (the run stops, R171); an exhausted quota or a stream cut is a
`ModelCallError` (recorded per instance). `_send` is the one place a request leaves the
process (the test suite guards it).
"""

import json
import os
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx2

from denckring_bench.models import ModelCallError, ModelSetupError

RETRY_STATUS = frozenset({429, 500, 502, 503, 504, 529})
SETUP_STATUS = frozenset({400, 401, 403, 404, 422})
MAX_RETRIES = 6
#: Errors of opening the connection, before any byte of the request was sent: retried with the
#: same backoff and cap as `RETRY_STATUS`.
CONNECT_ERRORS = (httpx2.ConnectError, httpx2.ConnectTimeout)
#: The longest this client waits before one retry, whatever `Retry-After` asks.
MAX_WAIT_S = 120.0
TIMEOUT = httpx2.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)

#: A 429 carrying one of these codes (or one ending in a suffix) is a spent quota, which no
#: wait cures: it is not retried.
QUOTA_CODES = frozenset({"insufficient_quota", "credit_balance_exhausted"})
QUOTA_SUFFIXES = ("_spend_limit_exceeded", "_usage_limit_exceeded")
#: A 400 carrying one of these codes judges one prompt, not the request's shape (OpenAI's
#: `invalid_prompt`, its usage policy): this instance's recorded error, not a setup error.
PROMPT_CODES = frozenset({"invalid_prompt"})
REQUEST_ID_HEADERS = ("x-request-id", "request-id", "x-goog-request-id")
ERROR_TEXT_LIMIT = 500

#: The backends whose seed field is a 32-bit integer (Gemini's `seed`, Mistral's `random_seed`):
#: each call sends `int32_seed` of the bench's 63-bit call seed, and the manifest's recorded
#: call-seed rule says so (`run.call_seed_rule`).
INT32_SEED_BACKENDS = frozenset({"gemini", "mistral"})
INT32_SEED_RULE = "; the API takes a 32-bit seed, so each call sends that seed % 2**31"


def int32_seed(seed: int) -> int:
    """The call seed as the 32-bit integer Gemini and Mistral take (`INT32_SEED_RULE`)."""
    return seed % 2**31


@dataclass(frozen=True)
class ServerEvent:
    event: str | None
    data: str


@dataclass(frozen=True)
class Streamed:
    events: list[ServerEvent]
    first_event_s: float | None
    retries: int
    request_id: str | None


class Unreadable(Exception):
    """A provider payload not of the documented shape; a backend reports it as a
    `ModelCallError` naming what it could not read."""


def as_dict(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise Unreadable(f"{where} is not an object")
    return value


def as_dicts(value: object, where: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise Unreadable(f"{where} is not a list of objects")
    return value


def as_count(usage: dict[str, Any], key: str, where: str) -> int:
    value = usage.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise Unreadable(f"{where}.{key} missing or not an integer")
    return value


def require_key(variable: str, entry: str) -> str:
    """The API key from the environment, or a setup error saying where it comes from."""
    value = os.environ.get(variable)
    if not value:
        raise ModelSetupError(
            f"{variable} is not set; put the key in pass ({entry}) and allow .envrc"
        )
    return value


def _error_body(response: httpx2.Response) -> tuple[str, list[str]]:
    """The provider's message and its error codes/types, read from a failed response."""
    text = response.text
    try:
        data = json.loads(text)
    except ValueError:
        return text[:ERROR_TEXT_LIMIT], []
    error = data.get("error", data) if isinstance(data, dict) else None
    if isinstance(error, dict):
        codes = [str(error[k]) for k in ("code", "type", "status") if error.get(k) is not None]
        message = error.get("message")
        return str(message if message else text)[:ERROR_TEXT_LIMIT], codes
    return text[:ERROR_TEXT_LIMIT], []


def _is_quota(codes: list[str]) -> bool:
    return any(c in QUOTA_CODES or c.endswith(QUOTA_SUFFIXES) for c in codes)


def _retry_after(response: httpx2.Response) -> float | None:
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _backoff(retries: int) -> float:
    """Seconds before retry `retries + 1`: exponential, capped, with jitter."""
    return float(min(60, 2**retries)) * (0.5 + random.random() / 2)


def _parse_sse(lines: list[str]) -> list[ServerEvent]:
    events: list[ServerEvent] = []
    event: str | None = None
    data: list[str] = []
    for line in lines:
        if line == "":
            if data or event is not None:
                events.append(ServerEvent(event, "\n".join(data)))
            event, data = None, []
        elif line.startswith(":"):
            continue
        else:
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                event = value
            elif field == "data":
                data.append(value)
    if data or event is not None:
        events.append(ServerEvent(event, "\n".join(data)))
    return events


class ApiClient:
    """Server-sent events over HTTP to one provider, with retries (R170)."""

    def __init__(
        self,
        base_url: str,
        headers: Mapping[str, str],
        *,
        transport: httpx2.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self._sleep = sleep
        self._http = httpx2.Client(
            base_url=self.base_url, headers=dict(headers), transport=transport, timeout=TIMEOUT
        )

    def stream(self, path: str, body: dict[str, Any]) -> Streamed:
        retries = 0
        while True:
            start = time.perf_counter()
            first: float | None = None
            wait: float | None = None
            try:
                response = self._send("POST", path, body, stream=True)
            except CONNECT_ERRORS as exc:
                # Nothing was sent: retried as a transient status is (final review).
                if retries >= MAX_RETRIES:
                    raise ModelCallError(
                        f"{type(exc).__name__} from {path} after {retries} retries: {exc}"
                    ) from exc
                self._sleep(_backoff(retries))
                retries += 1
                continue
            except httpx2.HTTPError as exc:
                raise ModelCallError(f"{type(exc).__name__} from {path}: {exc}") from exc
            try:
                if response.is_success:
                    lines: list[str] = []
                    for line in response.iter_lines():
                        if first is None:
                            first = time.perf_counter() - start
                        lines.append(line.rstrip("\r\n"))
                    return Streamed(_parse_sse(lines), first, retries, self._request_id(response))
                response.read()
                status = response.status_code
                message, codes = _error_body(response)
                if status == 400 and PROMPT_CODES.intersection(codes):
                    raise ModelCallError(f"HTTP 400 from {path}: {', '.join(codes)}: {message}")
                if status in SETUP_STATUS:
                    raise ModelSetupError(f"HTTP {status} from {path}: {message}")
                if status == 429 and _is_quota(codes):
                    raise ModelCallError(
                        f"HTTP 429 from {path}: quota exhausted ({', '.join(codes)}): {message}"
                    )
                if status not in RETRY_STATUS:
                    raise ModelCallError(f"HTTP {status} from {path}: {message}")
                if retries >= MAX_RETRIES:
                    raise ModelCallError(
                        f"HTTP {status} from {path} after {retries} retries: {message}"
                    )
                wait = _retry_after(response)
            except httpx2.HTTPError as exc:
                raise ModelCallError(f"{type(exc).__name__} from {path}: {exc}") from exc
            finally:
                response.close()
            if wait is None:
                wait = _backoff(retries)
            self._sleep(min(wait, MAX_WAIT_S))
            retries += 1

    def back_off(self, retries: int) -> None:
        """Wait before retry `retries + 1` of a call the backend retries itself (R214), with
        the backoff of a transient status."""
        self._sleep(_backoff(retries))

    @staticmethod
    def _request_id(response: httpx2.Response) -> str | None:
        for name in REQUEST_ID_HEADERS:
            if name in response.headers:
                return response.headers[name]
        return None

    def _send(
        self, method: str, path: str, body: dict[str, Any] | None, *, stream: bool = False
    ) -> httpx2.Response:
        request = self._http.build_request(method, path, json=body)
        return self._http.send(request, stream=stream)
