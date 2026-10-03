"""A limit keeps a paired plan's groups whole (rulings R124, R133, R134), in `run`, the CLI and a
saved result alike (`limits`). FakeModel only, no network."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from denckring_bench.chronograms import RUNGS, chronogram_rows
from denckring_bench.cli import app
from denckring_bench.composition import Task
from denckring_bench.fakes import turn_witness_fake, witness_fake
from denckring_bench.limits import check_limit, group_of, group_size, limit_refusal, split_groups
from denckring_bench.lipograms import LENGTHS, lipogram_rows
from denckring_bench.manifest import Manifest, RunResult
from denckring_bench.mint import Instance
from denckring_bench.models import FakeModel, SamplingParams
from denckring_bench.positions import positions_rows
from denckring_bench.run import plan_instances, run
from denckring_bench.templates import Ladder, Suite
from denckring_bench.tiers import Exclusion, Row
from denckring_bench.turns import turns_rows

PARAMS = SamplingParams(max_tokens=64)

#: Each paired plan: its suite, ladder, rows, fake, and the size of one seed's group.
PAIRED: dict[
    str, tuple[Suite, Ladder, Callable[[], tuple[list[Row], list[Exclusion]]], Any, int]
] = {
    "turns": ("turns", "size", lambda: turns_rows("en"), turn_witness_fake, 2),
    "positions": ("positions", "size", lambda: positions_rows("en"), witness_fake, 2),
    "length": ("lipograms", "length", lambda: lipogram_rows("en", "length"), witness_fake, 4),
    "chronogram": ("chronogram", "size", lambda: chronogram_rows("en"), witness_fake, 2),
}


def _plan(name: str, n: int = 3) -> list[Task]:
    suite, ladder, rows, _, _ = PAIRED[name]
    return list(
        plan_instances(
            rows()[0], lang="en", seed=1, n=n, origin="minted", suite=suite, ladder=ladder
        )
    )


def _run(name: str, *, n: int = 2, limit: int | None = None) -> RunResult:
    suite, ladder, rows, fake, _ = PAIRED[name]
    model: FakeModel = fake(_plan(name, n))
    return run(
        rows()[0], model, PARAMS, lang="en", seed=1, n=n, origin="minted", limit=limit,
        excluded=[], suite=suite, ladder=ladder,
    )  # fmt: skip


@pytest.mark.parametrize("name", sorted(PAIRED))
def test_the_group_is_each_seeds_pair_or_every_rung(name: str) -> None:
    suite, ladder, _, _, size = PAIRED[name]
    assert group_size(suite, ladder) == size
    assert size == {"length": len(LENGTHS), "chronogram": len(RUNGS)}.get(name, 2)


@pytest.mark.parametrize("name", sorted(PAIRED))
def test_a_limit_is_accepted_exactly_when_it_keeps_every_group_whole(name: str) -> None:
    """The rule, over every limit up to the plan's length: the plan is seed-major, so its
    first `limit` instances split no seed's group exactly when the limit is a multiple of one
    group (ruling R134 for the length ladder and chronogram, R124 and R133 before it)."""
    suite, ladder, _, _, size = PAIRED[name]
    plan = _plan(name)
    for limit in range(1, len(plan) + 1):
        whole = not split_groups(plan[:limit], suite, ladder)
        assert whole == (limit % size == 0), limit
        assert (limit_refusal(suite, ladder, limit) is None) == whole, limit


@pytest.mark.parametrize("name", sorted(PAIRED))
def test_a_group_is_one_seeds_adjacent_instances(name: str) -> None:
    suite, ladder, _, _, size = PAIRED[name]
    plan = _plan(name)
    groups = [group_of(task, suite) for task in plan]
    chunks = [groups[i : i + size] for i in range(0, len(groups), size)]
    assert all(len(set(chunk)) == 1 for chunk in chunks)
    assert len({chunk[0] for chunk in chunks}) == len(chunks)


@pytest.mark.parametrize(
    ("suite", "ladder"),
    [("constraints", "size"), (None, None), ("transforms", "size"), ("lipograms", "size"),
     ("lipograms", None), ("vigilance", "size")],
)  # fmt: skip
def test_an_unpaired_plan_takes_any_limit(suite: str | None, ladder: Ladder | None) -> None:
    assert group_size(suite, ladder) == 1
    for limit in (None, 1, 2, 3, 7):
        check_limit(suite, ladder, limit)


@pytest.mark.parametrize("name", sorted(PAIRED))
def test_run_refuses_a_limit_that_splits_a_group(name: str) -> None:
    size = PAIRED[name][4]
    with pytest.raises(ValueError, match=f"multiple of {size}"):
        _run(name, limit=size + 1)


@pytest.mark.parametrize("name", ["length", "chronogram"])
def test_a_limited_run_keeps_every_rung_of_the_seeds_it_runs(name: str) -> None:
    size = PAIRED[name][4]
    result = _run(name, n=3, limit=2 * size)
    seeds: dict[int | None, set[int | None]] = {}
    for record in result.records:
        assert isinstance(record.instance, Instance)
        seeds.setdefault(record.instance.seed, set()).add(record.instance.words)
    assert len(seeds) == 2
    assert all(len(rungs) == size for rungs in seeds.values())


@pytest.mark.parametrize(
    ("args", "size"),
    [
        (["--suite", "lipograms", "--ladder", "length"], len(LENGTHS)),
        (["--suite", "chronogram"], len(RUNGS)),
        (["--suite", "turns"], 2),
        (["--suite", "positions"], 2),
    ],
)
def test_cli_refuses_a_limit_that_splits_a_group(
    tmp_path: Path, args: list[str], size: int
) -> None:
    out = tmp_path / "r.json"
    cli = ["run", "--fake", "--seed", "1", "--n", "2", *args, "--out", str(out)]
    result = CliRunner().invoke(app, [*cli, "--limit", str(size + 1)])
    assert result.exit_code == 2 and "--limit" in result.output and not out.exists()
    assert CliRunner().invoke(app, [*cli, "--limit", str(size)]).exit_code == 0


@pytest.mark.parametrize("name", sorted(PAIRED))
def test_a_manifest_refuses_a_limit_that_splits_a_group(name: str) -> None:
    result = _run(name)
    size = PAIRED[name][4]
    data = result.manifest.model_dump(mode="json")
    Manifest.model_validate({**data, "limit": 2 * size})
    with pytest.raises(ValidationError, match=f"multiple of {size}"):
        Manifest.model_validate({**data, "limit": size + 1})


@pytest.mark.parametrize("name", sorted(PAIRED))
def test_a_result_refuses_records_that_split_a_group(name: str) -> None:
    """Review M3: a hand-merged or older result whose records split a seed's group (here, its
    last record dropped) is refused on load, whatever its limit says."""
    result = _run(name)
    data = result.model_dump(mode="json")
    RunResult.model_validate(data)
    with pytest.raises(ValidationError, match="split a group"):
        RunResult.model_validate({**data, "records": data["records"][:-1]})
