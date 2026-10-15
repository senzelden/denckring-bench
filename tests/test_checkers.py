"""Checker versions of a run's rows (spec D17, R183)."""

from pathlib import Path

from denckring import describe, get
from typer.testing import CliRunner

from denckring_bench.checkers import checker_versions
from denckring_bench.cli import app
from denckring_bench.composition import Task
from denckring_bench.manifest import RunResult
from denckring_bench.mint import from_fixture, mintable_pool
from denckring_bench.models import FakeModel, ModelCallError, SamplingParams
from denckring_bench.run import plan_instances, run, task_parts


def _plan() -> list[Task]:
    rows, _ = mintable_pool("en")
    return list(plan_instances(rows, lang="en", seed=1, n=1, origin="minted"))


def test_every_planned_row_has_its_published_version() -> None:
    plan = _plan()
    versions = checker_versions(plan)
    for task in plan:
        for part in task_parts(task):
            assert versions[part.procedure_id] == describe(part.procedure_id).checker_version


def test_delegated_rows_are_included() -> None:
    versions = checker_versions(_plan())
    for pid in list(versions):
        for delegate in get(pid).composes:
            assert delegate in versions, (pid, delegate)


def test_a_multiple_constraints_entries_are_included() -> None:
    """Its delegates are dynamic (named by its params), so `composes` does not list them."""
    versions = checker_versions(from_fixture("multiple_constraint", "en"))
    assert set(versions) == {"multiple_constraint", "univocalic", "lipogram"}
    assert versions["lipogram"] == describe("lipogram").checker_version


def test_the_static_map_is_what_the_reports_say(tmp_path: Path) -> None:
    """Computed at planning, equal to the union of the scored reports' own maps."""
    out = tmp_path / "run.json"
    result = CliRunner().invoke(
        app, ["run", "--fake", "--fixture-params", "--seed", "1", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    run_result = RunResult.load(out)
    seen: dict[str, int] = {}
    for record in run_result.records:
        for report in record.reports or []:
            assert report.provenance is not None
            seen |= report.provenance.checkers
    assert seen
    assert run_result.manifest.checker_versions is not None
    assert seen == run_result.manifest.checker_versions


def test_a_run_with_no_answer_still_records_its_versions() -> None:

    def down(prompt: str) -> str:
        raise ModelCallError("network down")

    rows, _ = mintable_pool("en")
    result = run(
        rows,
        FakeModel(down),
        SamplingParams(max_tokens=64),
        lang="en",
        seed=0,
        n=1,
        origin="minted",
        limit=2,
        excluded=[],
    )
    assert all(r.reports is None for r in result.records)
    assert result.manifest.checker_versions
