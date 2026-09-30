import anthropic
import pytest
from anthropic.types import Message, MessageParam

from denckring_bench.models import AnthropicModel, SamplingParams

_real_send = AnthropicModel._send


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that forgets `--fake` fails loudly instead of spending money.

    `AnthropicModel._send`, which every single- and multi-turn request goes through, refuses
    whenever the model holds a real `anthropic.Anthropic` client; the request-shape tests in
    `test_models.py` hand it a stub client and still run.
    """

    def guarded(
        self: AnthropicModel, messages: list[MessageParam], params: SamplingParams
    ) -> Message:
        if isinstance(self._client, anthropic.Anthropic):
            # `pytest.fail` raises a BaseException, which the run loop's per-instance catch
            # (API errors only, rulings R22 and R54) could never swallow into an error record.
            pytest.fail("test reached the network: AnthropicModel._send with a real client")
        return _real_send(self, messages, params)

    monkeypatch.setattr(AnthropicModel, "_send", guarded)
