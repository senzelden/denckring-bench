"""The 'stopped by server' rate (spec D14, ruling R166): calls whose Ollama stream ended without
its final chunk, over instances. Such a call stays a failed instance; the rate labels it. No
network."""

from pathlib import Path

from test_manifest import _fake_run, _record
from typer.testing import CliRunner

from denckring_bench.cli import app
from denckring_bench.manifest import Aggregates, InstanceRecord, RunResult
from denckring_bench.models import SERVER_STOP, ModelCallError


def _errored(error: str) -> InstanceRecord:
    return _record("a", "lipogram", True, None).model_copy(update={"error": error})


def _stopped() -> InstanceRecord:
    try:
        raise ModelCallError(f"Ollama answer not finished normally ({SERVER_STOP})")
    except ModelCallError as exc:
        return _errored(f"{type(exc).__name__}: {exc}")


def test_the_server_stop_rate_is_stopped_calls_over_instances() -> None:
    records = [
        _stopped(),
        _errored("OSError: x"),
        _record("a", "lipogram", True, "fenced"),
        _record("a", "lipogram", True, "fenced"),
    ]
    agg = Aggregates.from_records(records)
    assert agg.server_stop_rate == 0.25
    assert agg.error == 2  # a server stop is still a model error
    assert agg.pass_at_1_strict == 0.0  # and still a failed instance


def test_no_instances_has_no_server_stop_rate() -> None:
    assert Aggregates.from_records([]).server_stop_rate is None


def test_a_result_written_before_the_server_stop_rate_is_recomputed() -> None:
    data = _fake_run().model_dump(mode="json")
    del data["aggregates"]["server_stop_rate"]
    assert RunResult.model_validate(data).aggregates.server_stop_rate == 0.0


def test_the_summary_prints_the_server_stop_rate(tmp_path: Path) -> None:
    out = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", "--n", "2", "--out", str(tmp_path / "r.json")]
    )
    assert out.exit_code == 0, out.output
    assert "stopped by server=" in out.output
