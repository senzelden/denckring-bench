import anthropic
import pytest

from denckring_bench.models import AnthropicModel, Completion, SamplingParams

_real_complete = AnthropicModel.complete


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that forgets `--fake` fails loudly instead of spending money.

    `AnthropicModel.complete` refuses whenever the model holds a real `anthropic.Anthropic`
    client; the request-shape tests in `test_models.py` hand it a stub client and still run.
    """

    def guarded(self: AnthropicModel, prompt: str, *, params: SamplingParams) -> Completion:
        if isinstance(self._client, anthropic.Anthropic):
            # `pytest.fail` raises a BaseException, which the run loop's per-instance
            # `except Exception` (ruling R22) cannot swallow into an error record.
            pytest.fail("test reached the network: AnthropicModel.complete with a real client")
        return _real_complete(self, prompt, params=params)

    monkeypatch.setattr(AnthropicModel, "complete", guarded)
