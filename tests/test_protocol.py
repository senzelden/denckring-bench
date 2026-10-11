"""The run protocol and `departures` (spec D14, R159-R160)."""

from pathlib import Path

import pytest
from test_manifest import _fake_run
from typer.testing import CliRunner

from denckring_bench import protocol
from denckring_bench.cli import app
from denckring_bench.manifest import Manifest, RunResult
from denckring_bench.models import ANTHROPIC_BACKEND, Backend, OllamaInfo, SamplingParams
from denckring_bench.protocol import PROMPT_RESERVE, PROTOCOL_VERSION, load
from denckring_bench.templates import MalformedTemplateFile

_P1 = load("1")


def departures(manifest: Manifest) -> tuple[str, ...]:
    """Protocol 1's departures: the tests below name its values."""
    return protocol.departures(manifest, _P1)


@pytest.fixture(scope="module")
def manifest(tmp_path_factory: pytest.TempPathFactory) -> Manifest:
    out = tmp_path_factory.mktemp("protocol") / "fake.json"
    argv = ["run", "--fake", "--seed", "1", "--suite", "vigilance", "--out", str(out)]
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 0, result.output
    return RunResult.load(out).manifest


def _ollama(think: bool | str | None, caps: list[str], num_ctx: int = 40960) -> Backend:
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


def test_protocol_1_keeps_its_values() -> None:
    p = load("1")
    assert (p.version, p.max_tokens, p.anthropic_effort, p.ollama_think) == (
        "1",
        32000,
        "high",
        True,
    )
    assert PROMPT_RESERVE == 1024


def _manifest(sampling: SamplingParams, backend: Backend | None) -> Manifest:
    return _fake_run().manifest.model_copy(update={"sampling": sampling, "backend": backend})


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


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_a_level_name_counts_as_think_on(manifest: Manifest, level: str) -> None:
    m = manifest.model_copy(
        update={
            "backend": _ollama(think=level, caps=["thinking"]),
            "sampling": SamplingParams(max_tokens=32000),
        }
    )
    assert departures(m) == ()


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


def test_every_version_is_kept_and_the_newest_is_the_default() -> None:
    assert protocol.versions() == ("1", "2")
    assert protocol.load().version == protocol.PROTOCOL_VERSION == PROTOCOL_VERSION == "2"
    assert protocol.load("1").anthropic_effort == "high"


def test_an_unknown_version_names_the_known_ones() -> None:
    with pytest.raises(MalformedTemplateFile, match="known: 1, 2"):
        load("9")


def test_protocol_2_judges_a_run_at_the_level_it_recorded() -> None:
    p2 = protocol.load("2")
    ok = _manifest(SamplingParams(max_tokens=32000, reasoning="low"), Backend(name="openai"))
    assert protocol.departures(ok, p2) == ()


def test_protocol_2_refuses_a_run_without_a_level() -> None:
    p2 = protocol.load("2")
    old = _manifest(SamplingParams(max_tokens=32000), Backend(name="anthropic"))
    assert protocol.departures(old, p2) == ("no reasoning level",)


def test_protocol_2_reads_an_old_runs_level() -> None:
    p2 = protocol.load("2")
    sonnet = _manifest(SamplingParams(max_tokens=32000, effort="high"), Backend(name="anthropic"))
    assert protocol.departures(sonnet, p2) == ()


def test_protocol_2_keeps_the_budget_and_the_context_floor() -> None:
    p2 = protocol.load("2")
    short = _manifest(SamplingParams(max_tokens=16000, reasoning="high"), Backend(name="openai"))
    assert protocol.departures(short, p2) == ("max_tokens 16000, not 32000",)
    tight = _manifest(
        SamplingParams(max_tokens=32000), _ollama(think=True, caps=["thinking"], num_ctx=32768)
    )
    assert protocol.departures(tight, p2) == ("num_ctx 32768, below 33024",)


def test_protocol_2_judges_a_fake_run_on_its_sampling_alone(manifest: Manifest) -> None:
    assert protocol.departures(manifest, protocol.load("2")) == ()


@pytest.mark.parametrize("name", ["openai", "gemini", "mistral"])
def test_protocol_1_does_not_name_the_new_backends(name: str) -> None:
    # Final review: protocol 1 names settings for Anthropic and Ollama only, so a run on another
    # backend departs it, and complies with protocol 2 at the level it recorded.
    run = _manifest(
        SamplingParams(max_tokens=32000, reasoning="high"),
        Backend(name=name, reasoning_sent="x"),  # type: ignore[arg-type]
    )
    assert departures(run) == (f"backend {name} not in protocol 1",)
    assert protocol.departures(run, protocol.load("2")) == ()
