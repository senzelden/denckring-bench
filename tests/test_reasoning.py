"""The reasoning scale (spec D15, R167, R168). No network."""

import json

import pytest
from test_manifest import _fake_run

from denckring_bench.manifest import Manifest
from denckring_bench.models import Backend, OllamaInfo, SamplingParams
from denckring_bench.reasoning import LEVELS, level_of


def _with(sampling: SamplingParams, backend: Backend | None) -> Manifest:
    m = _fake_run().manifest
    return m.model_copy(update={"sampling": sampling, "backend": backend})


def _ollama(family: str, think: bool | str | None) -> Backend:
    info = OllamaInfo(
        url="u", server_version="0.24.0", model="m", digest="d", family=family,
        parameter_size="1B", quantization_level="q", context_length=65536,
        capabilities=["completion", "thinking"], think=think, num_ctx=40960,
    )  # fmt: skip
    return Backend(name="ollama", seeded=True, ollama=info)


def test_the_scale_is_four_levels_in_order() -> None:
    assert LEVELS == ("off", "low", "medium", "high")


def test_a_recorded_level_is_the_level() -> None:
    m = _with(SamplingParams(max_tokens=32000, reasoning="low"), Backend(name="openai"))
    assert level_of(m) == "low"


@pytest.mark.parametrize(
    ("effort", "level"), [("high", "high"), ("medium", "medium"), ("low", "low"), (None, None)]
)
def test_an_old_anthropic_run_is_at_its_effort(effort: str | None, level: str | None) -> None:
    m = _with(SamplingParams(max_tokens=32000, effort=effort), Backend(name="anthropic"))  # type: ignore[arg-type]
    assert level_of(m) == level


def test_an_old_anthropic_run_at_xhigh_has_no_level() -> None:
    m = _with(SamplingParams(max_tokens=32000, effort="xhigh"), Backend(name="anthropic"))
    assert level_of(m) is None


@pytest.mark.parametrize(
    ("family", "think", "level"),
    [("gemma4", True, "high"), ("gemma4", False, "off"), ("gptoss", True, "medium"),
     ("gptoss", False, "off"), ("gptoss", "high", "high"), ("llama", None, "off")],
)  # fmt: skip
def test_an_old_ollama_run_is_at_what_its_think_meant(
    family: str, think: bool | str | None, level: str | None
) -> None:
    assert level_of(_with(SamplingParams(max_tokens=32000), _ollama(family, think))) == level


def test_a_fake_run_has_no_level() -> None:
    assert level_of(_with(SamplingParams(max_tokens=32000), Backend(name="fake"))) is None


def test_an_unset_level_is_not_written() -> None:
    """A result written before the scale rewrites byte for byte (R167)."""
    sampling = json.loads(SamplingParams(max_tokens=32000).model_dump_json())
    backend = json.loads(Backend(name="anthropic").model_dump_json())
    assert "reasoning" not in sampling
    assert "reasoning_sent" not in backend
    both = json.loads(SamplingParams(max_tokens=1, reasoning="low").model_dump_json())
    sent = json.loads(Backend(name="openai", reasoning_sent="effort=low").model_dump_json())
    assert both["reasoning"] == "low" and sent["reasoning_sent"] == "effort=low"
