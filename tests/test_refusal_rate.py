"""The refusal rate (spec D13, ruling R153): `refused / instances`, beside the
extraction-failure rate it is part of. No network."""

from pathlib import Path

from test_manifest import _fake_run, _record
from typer.testing import CliRunner

from denckring_bench.cli import app
from denckring_bench.extract import ExtractionStatus
from denckring_bench.manifest import Aggregates, InstanceRecord, RunResult


def _records(*statuses: ExtractionStatus) -> list[InstanceRecord]:
    return [_record("a", "lipogram", True, s) for s in statuses]


def test_the_refusal_rate_is_refused_over_instances() -> None:
    agg = Aggregates.from_records(_records("refused", "fenced", "fenced", "empty"))
    assert agg.refusal_rate == 0.25
    assert agg.extraction_failure_rate == 0.5  # refusals still count there too


def test_no_instances_has_no_refusal_rate() -> None:
    assert Aggregates.from_records([]).refusal_rate is None


def test_a_result_written_before_the_refusal_rate_is_recomputed() -> None:
    data = _fake_run().model_dump(mode="json")
    del data["aggregates"]["refusal_rate"]
    assert RunResult.model_validate(data).aggregates.refusal_rate == 0.0


def test_the_summary_prints_the_refusal_rate(tmp_path: Path) -> None:
    out = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", "--n", "2", "--out", str(tmp_path / "r.json")]
    )
    assert out.exit_code == 0, out.output
    assert "refusal rate=" in out.output
