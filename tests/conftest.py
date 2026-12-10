import os

# Typer forces a colour terminal when GITHUB_ACTIONS, FORCE_COLOR or PY_COLORS is set, read once at
# import; the ANSI codes then split the option names the usage-error tests look for. Set before
# anything imports Typer.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"

from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types import MessageParam

from denckring_bench.api import ApiClient
from denckring_bench.models import AnthropicModel, OllamaClient, SamplingParams, _Sent

_real_send = AnthropicModel._send
_real_ollama_send = OllamaClient._send
_real_api_send = ApiClient._send


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that forgets `--fake` fails loudly instead of spending money or local compute.

    `AnthropicModel._send`, which every single- and multi-turn request goes through, refuses
    whenever the model holds a real `anthropic.Anthropic` client; the request-shape tests in
    `test_models.py` hand it a stub client and still run. `OllamaClient._send`, which every
    Ollama request goes through (the model's calls and `connect`'s questions), refuses unless
    the client was built on an `httpx2.MockTransport`.

    `pytest.fail` raises a BaseException, which the run loop's per-instance catch (API errors
    only, rulings R22 and R54) could never swallow into an error record.
    """

    def guarded(
        self: AnthropicModel, messages: list[MessageParam], params: SamplingParams
    ) -> _Sent:
        if isinstance(self._client, anthropic.Anthropic):
            pytest.fail("test reached the network: AnthropicModel._send with a real client")
        return _real_send(self, messages, params)

    def guarded_ollama(
        self: OllamaClient,
        method: str,
        path: str,
        body: dict[str, Any] | None,
        *,
        stream: bool = False,
    ) -> httpx2.Response:
        if not isinstance(self._transport, httpx2.MockTransport):
            pytest.fail(f"test reached the network: OllamaClient._send {method} {path}")
        return _real_ollama_send(self, method, path, body, stream=stream)

    def guarded_api(
        self: ApiClient,
        method: str,
        path: str,
        body: dict[str, Any] | None,
        *,
        stream: bool = False,
    ) -> httpx2.Response:
        if not isinstance(self._transport, httpx2.MockTransport):
            pytest.fail(f"test reached the network: ApiClient._send {method} {path}")
        return _real_api_send(self, method, path, body, stream=stream)

    monkeypatch.setattr(AnthropicModel, "_send", guarded)
    monkeypatch.setattr(OllamaClient, "_send", guarded_ollama)
    monkeypatch.setattr(ApiClient, "_send", guarded_api)
