"""Pooling runs over seeds (spec D13, ruling R150): `pooling` and the `report` command."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from denckring_bench.cli import app
from denckring_bench.composition import Composite
from denckring_bench.manifest import Aggregates, FirstAnswers, Manifest, RunResult
from denckring_bench.mint import Instance
from denckring_bench.pooling import (
    MODEL_FIELDS,
    PER_RUN_FIELDS,
    SUITE_LABELS,
    IncompatibleRuns,
    PooledSuite,
    fingerprint,
    pool,
    strict_units,
    suite_label,
    unit_key,
    unit_row,
)
from denckring_bench.stats import wilson_interval
from denckring_bench.upstream import BenchSource


def _fake_path(tmp_path: Path, seed: int, *args: str) -> Path:
    """A real result file, written by `run --fake` with `args`."""
    name = re.sub(r"[^A-Za-z0-9]+", "_", " ".join(args)) or "default"
    out = tmp_path / f"{name}-seed{seed}.json"
    if not out.exists():
        argv = ["run", "--fake", "--seed", str(seed), *args, "--out", str(out)]
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, result.output
    return out


def _fake(tmp_path: Path, seed: int, *args: str) -> RunResult:
    return RunResult.load(_fake_path(tmp_path, seed, *args))


def _with_manifest(result: RunResult, **update: Any) -> RunResult:
    return result.model_copy(update={"manifest": result.manifest.model_copy(update=update)})


# --- strict units ---------------------------------------------------------------------------


def test_strict_units_mean_is_the_runs_strict_pass_rate(tmp_path: Path) -> None:
    for args in (["--suite", "vigilance"], ["--suite", "turns"], []):
        result = _fake(tmp_path, 1, *args)
        units = strict_units(result.records)
        expected = (
            result.aggregates.turns.conversations.pass_at_1_strict
            if result.aggregates.turns is not None
            else result.aggregates.pass_at_1_strict
        )
        assert result.manifest.suite != "turns" or result.aggregates.turns is not None
        assert sum(units) / len(units) == expected


def test_strict_units_count_a_turns_run_by_conversation(tmp_path: Path) -> None:
    result = _fake(tmp_path, 1, "--suite", "turns")
    assert result.aggregates.turns is not None
    units = strict_units(result.records)
    assert len(units) == result.aggregates.turns.conversations.conversations
    assert len(units) < len(result.records)  # the controls are not units


def test_an_unscored_unit_counts_as_failed(tmp_path: Path) -> None:
    result = _fake(tmp_path, 1, "--suite", "vigilance")
    passing = next(
        r for r, unit in zip(result.records, strict_units(result.records), strict=True) if unit
    )
    unscored = passing.model_copy(update={"report": None, "extraction": None})
    assert strict_units([passing, unscored]) == [True, False]


# --- pooling --------------------------------------------------------------------------------


def test_two_seeds_pool_into_one_suite_with_both_records(tmp_path: Path) -> None:
    a, b = _fake(tmp_path, 1, "--suite", "vigilance"), _fake(tmp_path, 2, "--suite", "vigilance")
    [pooled] = pool([a, b])
    assert pooled.seeds == (1, 2)
    assert pooled.aggregates == Aggregates.from_records([*a.records, *b.records])
    assert set(pooled.per_seed_strict) == {1, 2}


def test_the_pooled_strict_rate_is_over_every_seeds_units(tmp_path: Path) -> None:
    a, b = _fake(tmp_path, 1, "--suite", "vigilance"), _fake(tmp_path, 2, "--suite", "vigilance")
    [pooled] = pool([b, a])  # seeds sort, whatever order the runs came in
    units = strict_units(a.records) + strict_units(b.records)
    assert (pooled.model_id, pooled.label, pooled.seeds) == (
        a.manifest.model_id,
        "vigilance",
        (1, 2),
    )
    assert pooled.units == units
    assert pooled.strict == sum(units) / len(units)
    assert (pooled.strict_low, pooled.strict_high) == wilson_interval(int(sum(units)), len(units))
    assert pooled.per_seed_strict == {
        1: a.aggregates.pass_at_1_strict,
        2: b.aggregates.pass_at_1_strict,
    }


def test_only_per_run_fields_differ_between_seeds(tmp_path: Path) -> None:
    a, b = _fake(tmp_path, 1), _fake(tmp_path, 2)
    diff = {k for k, v in a.manifest.model_dump().items() if b.manifest.model_dump()[k] != v}
    assert diff <= PER_RUN_FIELDS


def test_a_repeated_seed_is_refused(tmp_path: Path) -> None:  # Review Focus 2
    a = _fake(tmp_path, 1)
    with pytest.raises(IncompatibleRuns, match="seed 1"):
        pool([a, a])


def test_different_suites_and_levels_are_grouped_apart(tmp_path: Path) -> None:  # Focus 1
    runs = [
        _fake(tmp_path, 1),
        _fake(tmp_path, 1, "--level", "hard"),
        _fake(tmp_path, 1, "--suite", "vigilance"),
    ]
    assert sorted(p.label for p in pool(runs)) == [
        "constraints-easy",
        "constraints-hard",
        "vigilance",
    ]


def test_different_models_are_grouped_apart(tmp_path: Path) -> None:
    a, b = _fake(tmp_path, 1), _fake(tmp_path, 2)
    other = _with_manifest(b, model_id="another-model")
    assert sorted((p.model_id, p.seeds) for p in pool([a, other])) == [
        ("another-model", (2,)),
        (a.manifest.model_id, (1,)),
    ]


def test_a_different_size_in_one_group_is_refused(tmp_path: Path) -> None:
    a, b = _fake(tmp_path, 1, "--n", "1"), _fake(tmp_path, 2, "--n", "2")
    with pytest.raises(IncompatibleRuns, match=r"differ in n, not only"):
        pool([a, b])


def test_any_other_manifest_difference_is_refused(tmp_path: Path) -> None:
    a, b = _fake(tmp_path, 1), _fake(tmp_path, 2)
    with pytest.raises(IncompatibleRuns, match="python_version"):
        pool([a, _with_manifest(b, python_version="3.0.0")])


def test_a_replays_source_run_may_differ_but_not_its_model(tmp_path: Path) -> None:
    # A replay of each seed names that seed's own source run: its time and records digest
    # cannot match. The source's model and the dropped thinking must.
    a, b = _fake(tmp_path, 1), _fake(tmp_path, 2)
    source = FirstAnswers(model_id="m", started_at="t1", records_sha256="d1")
    other = FirstAnswers(model_id="m", started_at="t2", records_sha256="d2")
    a1 = _with_manifest(a, first_answers_from=source)
    [pooled] = pool([a1, _with_manifest(b, first_answers_from=other)])
    assert pooled.seeds == (1, 2)
    moved = other.model_copy(update={"model_id": "another"})
    with pytest.raises(IncompatibleRuns, match="first_answers_from"):
        pool([a1, _with_manifest(b, first_answers_from=moved)])


def test_suite_labels(tmp_path: Path) -> None:
    m = _fake(tmp_path, 1).manifest
    cases: list[tuple[dict[str, Any], str]] = [
        ({}, "constraints-easy"),
        ({"level": "hard"}, "constraints-hard"),
        ({"compose": 2, "level": "hard"}, "compose2-hard"),
        ({"suite": "transforms"}, "transforms-easy"),
        ({"suite": "lipograms"}, "lipograms"),
        ({"suite": "lipograms", "ladder": "size"}, "lipograms"),
        ({"suite": "lipograms", "ladder": "length"}, "lipograms-length"),
        ({"suite": "chronogram"}, "chronogram"),
        ({"suite": "vigilance"}, "vigilance"),
        ({"suite": "turns"}, "turns"),
        ({"suite": "positions"}, "positions"),
    ]
    for update, label in cases:
        assert suite_label(m.model_copy(update=update)) == label, update
        assert label in SUITE_LABELS, label


# --- the report command ---------------------------------------------------------------------


def test_report_prints_each_suite_and_the_seed_spread(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, s, "--suite", "vigilance") for s in (1, 2)]
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    assert out.exit_code == 0
    assert "vigilance" in out.output and "seeds=1,2" in out.output


def test_report_prints_the_pooled_line_and_the_suites_summary(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, s, "--suite", "vigilance") for s in (1, 2)]
    [pooled] = pool([RunResult.load(p) for p in paths])
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    # A run from a dirty checkout (this one, while editing) is warned of first.
    lines = [line for line in out.output.splitlines() if not line.startswith("warning:")]
    assert lines[0] == f"model={pooled.subject}"
    assert lines[1].startswith(f"vigilance seeds=1,2 units={len(pooled.units)} strict=")
    assert "per seed: 1=" in lines[1] and "refusal rate=" in lines[1]
    assert "stopped by server=" in lines[1]
    assert "truncated=" in lines[1]
    assert any(line.startswith("pass@1 95% Wilson interval=") for line in lines[2:])


def test_report_refuses_incompatible_runs_with_exit_2(tmp_path: Path) -> None:
    path = _fake_path(tmp_path, 1)
    out = CliRunner().invoke(app, ["report", str(path), str(path)])
    assert out.exit_code == 2 and "seed 1" in out.output


def test_report_writes_the_pooled_suites(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, s, "--suite", "vigilance") for s in (1, 2)]
    target = tmp_path / "pooled.json"
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--out", str(target)])
    assert out.exit_code == 0, out.output
    data = json.loads(target.read_text(encoding="utf-8"))
    assert [PooledSuite.model_validate(p) for p in data["pooled"]] == pool(
        [RunResult.load(p) for p in paths]
    )


def test_report_will_not_overwrite(tmp_path: Path) -> None:
    path = _fake_path(tmp_path, 1)
    target = tmp_path / "pooled.json"
    target.write_text("{}", encoding="utf-8")
    out = CliRunner().invoke(app, ["report", str(path), "--out", str(target)])
    assert out.exit_code == 2 and "exists" in out.output
    assert target.read_text(encoding="utf-8") == "{}"


# --- the fingerprint ------------------------------------------------------------------------


def _as_another_model(result: RunResult) -> RunResult:
    """`result` as if another model on another backend and machine had answered it."""
    m = result.manifest
    assert m.backend is not None
    return _with_manifest(
        result,
        model_id="another",
        backend=m.backend.model_copy(update={"name": "ollama", "seeded": True}),
        sampling=m.sampling.model_copy(update={"max_tokens": 1234}),
        call_seed_rule="another rule",
        python_version="3.0.0",
        bench_source=BenchSource(git_head="f" * 40, dirty=True),
        seed=99,
        started_at="another time",
    )


def test_two_models_runs_of_one_suite_share_a_fingerprint(tmp_path: Path) -> None:
    a = _fake(tmp_path, 1, "--suite", "vigilance")
    b = _as_another_model(a)
    assert fingerprint(a.manifest) == fingerprint(b.manifest)
    [pa, pb] = pool([a, b])
    assert pa.model_id != pb.model_id and pa.fingerprint == pb.fingerprint
    assert re.fullmatch(r"[0-9a-f]{16}", pa.fingerprint)


def test_a_replays_source_model_does_not_move_the_fingerprint(tmp_path: Path) -> None:
    a = _fake(tmp_path, 1)
    source = FirstAnswers(model_id="m", started_at="t1", records_sha256="d1")
    other = FirstAnswers(model_id="x", started_at="t2", records_sha256="d2", thinking="dropped")
    replay = _with_manifest(a, first_answers_from=source)
    assert fingerprint(replay.manifest) == fingerprint(
        _with_manifest(a, first_answers_from=other).manifest
    )
    assert fingerprint(replay.manifest) != fingerprint(a.manifest)  # a replay is not a run


@pytest.mark.parametrize(
    "update",
    [{"n": 7}, {"vigilance_template_version": "999"}, {"level": "hard"}, {"bench_version": "9"}],
)
def test_a_suite_defining_change_moves_the_fingerprint(
    tmp_path: Path, update: dict[str, Any]
) -> None:
    a = _fake(tmp_path, 1, "--suite", "vigilance")
    assert fingerprint(_with_manifest(a, **update).manifest) != fingerprint(a.manifest)


def test_model_fields_are_manifest_fields() -> None:
    from denckring_bench.manifest import Manifest

    assert Manifest.model_fields.keys() >= MODEL_FIELDS


def test_every_label_is_in_the_vocabulary(tmp_path: Path) -> None:
    m = _fake(tmp_path, 1).manifest
    assert suite_label(m) in SUITE_LABELS
    assert {"constraints-easy", "compose3-hard", "transforms-easy", "lipograms-length"} <= (
        SUITE_LABELS
    )
    assert {"vigilance", "turns", "positions", "chronogram", "lipograms"} <= SUITE_LABELS
    assert "transforms" not in SUITE_LABELS


def test_a_pooled_suite_carries_its_backend_and_protocol_departures(tmp_path: Path) -> None:
    [complying] = pool([_fake(tmp_path, 1, "--suite", "vigilance")])
    assert complying.backend == "fake" and complying.departures == ()
    [departing] = pool([_fake(tmp_path, 1, "--suite", "vigilance", "--max-tokens", "16000")])
    assert departing.departures == ("max_tokens 16000, not 32000",)


# --- per reasoning level (spec D15, R177) ----------------------------------------------------


def _at(result: RunResult, seed: int, **sampling: Any) -> RunResult:
    """`result` as seed `seed`, its sampling updated by `sampling`."""
    updated = result.manifest.sampling.model_copy(update=sampling)
    return _with_manifest(result, seed=seed, sampling=updated)


def test_runs_at_two_levels_pool_apart(tmp_path: Path) -> None:  # R177
    # Before R177 these were one group, refused because their sampling differs.
    a = _fake(tmp_path, 1, "--suite", "vigilance")
    low, high = _at(a, 1, reasoning="low"), _at(a, 2, reasoning="high")
    model = a.manifest.model_id
    assert [(p.subject, p.level, p.seeds) for p in pool([low, high])] == [
        (f"{model}@high", "high", (2,)),
        (f"{model}@low", "low", (1,)),
    ]


def test_a_run_with_no_level_is_named_by_its_model_alone(tmp_path: Path) -> None:
    a = _fake(tmp_path, 1, "--suite", "vigilance")
    [pooled] = pool([_at(a, 1, reasoning=None)])
    assert (pooled.level, pooled.subject) == (None, a.manifest.model_id)


def _sonnet(result: RunResult, seed: int, reasoning: str | None) -> RunResult:
    """`result` as an Anthropic run at effort high, its level recorded or (before the scale)
    not."""
    backend = result.manifest.backend
    assert backend is not None
    sampling = result.manifest.sampling.model_copy(
        update={"effort": "high", "reasoning": reasoning}
    )
    return _with_manifest(
        result,
        model_id="claude-x",
        seed=seed,
        backend=backend.model_copy(update={"name": "anthropic"}),
        sampling=sampling,
    )


def test_an_old_and_a_new_recording_of_one_level_do_not_pool(tmp_path: Path) -> None:  # R168
    a = _fake(tmp_path, 1, "--suite", "vigilance")
    old, new = _sonnet(a, 1, None), _sonnet(a, 2, "high")
    with pytest.raises(IncompatibleRuns) as refused:
        pool([old, new])
    assert str(refused.value) == (
        "claude-x@high vigilance: seeds 1 and 2 differ in sampling, not only in the per-run fields"
    )
    assert [p.subject for p in (*pool([old]), *pool([new]))] == ["claude-x@high"] * 2


# --- unit keys (R178) -----------------------------------------------------------------------


def _pooled(*results: RunResult) -> PooledSuite:
    (suite,) = pool(list(results))
    return suite


def test_two_models_answering_one_seed_share_their_unit_keys(tmp_path: Path) -> None:
    a = _fake(tmp_path, 1, "--suite", "vigilance")
    b = _with_manifest(a, model_id="another")
    first, second = _pooled(a), _pooled(b)
    assert first.model_id != second.model_id
    assert first.unit_keys == second.unit_keys
    assert len(first.unit_keys) == len(first.units) == len(first.unit_rows)
    assert len(set(first.unit_keys)) == len(first.unit_keys)


def test_different_seeds_have_disjoint_unit_keys(tmp_path: Path) -> None:
    one = _pooled(_fake(tmp_path, 1, "--suite", "vigilance"))
    two = _pooled(_fake(tmp_path, 2, "--suite", "vigilance"))
    assert not set(one.unit_keys) & set(two.unit_keys)


def test_a_turns_runs_keys_are_per_conversation_and_exclude_controls(tmp_path: Path) -> None:
    result = _fake(tmp_path, 1, "--suite", "turns")
    suite = _pooled(result)
    conversations = [
        r
        for r in result.records
        if isinstance(r.instance, Instance)
        and r.instance.suite == "turns"
        and r.instance.turns != 1
    ]
    assert suite.unit_keys == [unit_key(r) for r in conversations]
    assert len(suite.unit_keys) == len(suite.units) == len(suite.unit_rows)
    assert len(suite.unit_keys) < len(result.records)


def test_a_composites_row_joins_its_components(tmp_path: Path) -> None:
    result = _fake(tmp_path, 1, "--compose", "2")
    record = result.records[0]
    assert isinstance(record.instance, Composite)
    ids = [c.procedure_id for c in record.instance.components]
    assert unit_row(record) == "+".join(ids)
    assert "+" in unit_row(record)
    assert _pooled(result).unit_rows[0] == unit_row(record)


def test_a_single_row_instances_row_is_its_procedure(tmp_path: Path) -> None:
    result = _fake(tmp_path, 1)
    assert all(isinstance(r.instance, Instance) for r in result.records)
    assert [unit_row(r) for r in result.records] == [
        r.instance.procedure_id for r in result.records if isinstance(r.instance, Instance)
    ]


def test_the_pooled_keys_are_written_by_report(tmp_path: Path) -> None:
    path = _fake_path(tmp_path, 1, "--suite", "vigilance")
    out = tmp_path / "pooled.json"
    result = CliRunner().invoke(app, ["report", str(path), "--out", str(out)])
    assert result.exit_code == 0, result.output
    (suite,) = json.loads(out.read_text(encoding="utf-8"))["pooled"]
    assert len(suite["unit_keys"]) == len(suite["units"]) == len(suite["unit_rows"])


PRE_REPAIR = Path(__file__).parent / "data" / "pre-repair-result.json"

#: The pre-D17 formula; must never change.
OLD_FINGERPRINT = "11f99d577da3cefe"


def _manifest(**update: Any) -> Manifest:
    base = RunResult.load(PRE_REPAIR).manifest
    return base.model_copy(update=update)


def test_the_package_version_leaves_a_new_fingerprint_alone() -> None:
    a = _manifest(checker_versions={"lipogram": 1})
    prov = dict(a.denckring_provenance or {}) | {"denckring": "9.9.9"}
    b = a.model_copy(update={"denckring_provenance": prov})
    assert fingerprint(a) == fingerprint(b)


def test_a_checker_version_moves_the_fingerprint() -> None:
    a = _manifest(checker_versions={"lipogram": 1})
    b = _manifest(checker_versions={"lipogram": 2})
    assert fingerprint(a) != fingerprint(b)


def test_an_old_manifest_keeps_its_old_fingerprint() -> None:
    old = _manifest()
    assert old.checker_versions is None
    assert fingerprint(old) == OLD_FINGERPRINT
    prov = dict(old.denckring_provenance or {}) | {"denckring": "9.9.9"}
    assert fingerprint(old.model_copy(update={"denckring_provenance": prov})) != OLD_FINGERPRINT
