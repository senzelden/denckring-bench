"""The run protocol and `departures` (spec D14, R159-R160)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from denckring_bench.cli import app
from denckring_bench.manifest import Manifest, RunResult
from denckring_bench.models import ANTHROPIC_BACKEND, Backend, OllamaInfo, SamplingParams
from denckring_bench.protocol import PROMPT_RESERVE, PROTOCOL_VERSION, departures, load


@pytest.fixture(scope="module")
def manifest(tmp_path_factory: pytest.TempPathFactory) -> Manifest:
    out = tmp_path_factory.mktemp("protocol") / "fake.json"
    argv = ["run", "--fake", "--seed", "1", "--suite", "vigilance", "--out", str(out)]
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 0, result.output
    return RunResult.load(out).manifest


def _ollama(think: bool | None, caps: list[str], num_ctx: int = 40960) -> Backend:
    info = OllamaInfo(
        url="http://ollama.test",
        server_version="0.24.0",
        model="m:latest",
        digest="0" * 64,
        family="f",
        parameter_size="8.0B",
        quantization_level="Q4_K_M",
        context_length=131072,
        capabilities=caps,
        think=think,
        num_ctx=num_ctx,
        parameters=None,
    )
    return Backend(name="ollama", seeded=True, ollama=info)


def test_the_shipped_protocol_is_version_1() -> None:
    p = load()
    assert (p.version, p.max_tokens, p.anthropic_effort, p.ollama_think) == (
        "1",
        32000,
        "high",
        True,
    )
    assert p.version == PROTOCOL_VERSION
    assert PROMPT_RESERVE == 1024


def test_a_fake_run_complies_on_its_sampling_alone(manifest: Manifest) -> None:
    assert manifest.sampling.max_tokens == 32000
    assert departures(manifest) == ()
    other = manifest.model_copy(update={"sampling": SamplingParams(max_tokens=16000)})
    assert departures(other) == ("max_tokens 16000, not 32000",)


def test_a_sonnet_run_at_32000_and_high_complies(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": ANTHROPIC_BACKEND,
            "sampling": SamplingParams(max_tokens=32000, effort="high"),
        }
    )
    assert departures(m) == ()


def test_a_local_run_at_16000_departs(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": _ollama(think=True, caps=["thinking"]),
            "sampling": SamplingParams(max_tokens=16000),
        }
    )
    assert departures(m) == ("max_tokens 16000, not 32000",)


def test_think_off_on_a_thinking_model_departs(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": _ollama(think=False, caps=["thinking"]),
            "sampling": SamplingParams(max_tokens=32000),
        }
    )
    assert departures(m) == ("think off, not on",)


def test_a_model_that_cannot_think_complies_without_think(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": _ollama(think=None, caps=["completion"]),
            "sampling": SamplingParams(max_tokens=32000),
        }
    )
    assert departures(m) == ()


def test_another_effort_departs(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": ANTHROPIC_BACKEND,
            "sampling": SamplingParams(max_tokens=32000, effort="max"),
        }
    )
    assert departures(m) == ("effort max, not high",)


def test_a_context_that_can_fill_departs(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": _ollama(think=True, caps=["thinking"], num_ctx=32768),
            "sampling": SamplingParams(max_tokens=32000),
        }
    )
    assert departures(m) == ("num_ctx 32768, below 33024",)


def test_the_defaults_are_the_protocols(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert RunResult.load(out).manifest.sampling.max_tokens == load().max_tokens
