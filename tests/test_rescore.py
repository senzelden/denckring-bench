"""Re-scoring a stored run under the installed checkers (spec D17, ruling R185)."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from denckring_bench.cli import app
from denckring_bench.manifest import InstanceRecord, RescoredFrom, RunResult
from denckring_bench.pooling import fingerprint, pool
from denckring_bench.rescore import RescoreRefused, rescore
from denckring_bench.upstream import bench_source, upstream_source

#: A fixture run's first instances, enough for a test that needs no whole plan.
FEW = ("--fixture-params", "--limit", "6")


def _cli(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def _fake_run(tmp_path: Path, *args: str, name: str = "run.json") -> Path:
    """A fake run made with the CLI, as `tests/test_cli.py` makes them (seed 1 unless given)."""
    out = tmp_path / name
    seed = [] if "--seed" in args else ["--seed", "1"]
    result = _cli("run", "--fake", *seed, *args, "--out", str(out))
    assert result.exit_code == 0, result.output
    return out


def _verdicts(record: InstanceRecord) -> tuple[Any, ...]:
    reports = [
        (r.satisfied, r.score, sorted({v.rule for v in r.violations})) for r in record.reports or []
    ]
    return (*reports, record.length.met if record.length else None)


def _edit(src: Path, change: Callable[[dict[str, Any]], None]) -> None:
    """`change` applied to the first scored record of the JSON at `src`, written back."""
    data = json.loads(src.read_text(encoding="utf-8"))
    change(next(r for r in data["records"] if r["report"] is not None))
    src.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _flip_first_satisfied(src: Path) -> None:
    def flip(record: dict[str, Any]) -> None:
        report = record["report"]
        assert report["satisfied"] and not report["violations"]  # a golden text's
        report["satisfied"], report["score"] = False, 0.5

    _edit(src, flip)


def _edit_first(src: Path, key: str, change: Callable[[Any], Any]) -> None:
    def edit(record: dict[str, Any]) -> None:
        record[key] = change(record[key])

    _edit(src, edit)


def _edit_first_instance_param(src: Path) -> None:
    """The first string parameter of the first scored instance with its last letter doubled:
    still a valid parameter, but not what re-minting draws."""

    def edit(record: dict[str, Any]) -> None:
        params = record["instance"]["params"]
        key = next(k for k, v in params.items() if isinstance(v, str))
        params[key] += params[key][-1]

    _edit(src, edit)


def test_a_run_nothing_moved_in_is_carried_over(tmp_path: Path) -> None:
    src = _fake_run(tmp_path, "--fixture-params")
    before = src.read_bytes()
    out = tmp_path / "out.json"
    result = _cli("rescore", str(src), "--out", str(out))
    assert result.exit_code == 0, result.output
    assert "nothing moved" in result.output
    assert src.read_bytes() == before
    old, new = RunResult.load(src), RunResult.load(out)
    assert [r.completion for r in new.records] == [r.completion for r in old.records]
    assert [_verdicts(r) for r in new.records] == [_verdicts(r) for r in old.records]
    assert new.manifest.rescored_from == RescoredFrom(
        name=src.name, sha256=hashlib.sha256(before).hexdigest()
    )
    assert new.manifest.checker_versions
    # What re-checked it: the installed denckring and this checkout (R185).
    assert new.manifest.upstream_source == upstream_source()
    assert new.manifest.bench_source == bench_source()


def test_a_moved_verdict_is_refused_and_listed(tmp_path: Path) -> None:
    src = _fake_run(tmp_path, *FEW)
    _flip_first_satisfied(src)  # rewrites one stored report's `satisfied`: the checker "moved"
    before = src.read_bytes()
    result = _cli("rescore", str(src), "--out", str(tmp_path / "out.json"))
    assert result.exit_code == 2 and "round 0: satisfied False -> True" in result.stderr
    assert "nothing written" in result.stderr
    assert not (tmp_path / "out.json").exists()
    assert src.read_bytes() == before


def test_a_differing_prompt_is_refused(tmp_path: Path) -> None:
    src = _fake_run(tmp_path, *FEW)
    _edit_first(src, "prompt", lambda p: p + " ")
    result = _cli("rescore", str(src), "--out", str(tmp_path / "out.json"))
    assert result.exit_code == 2 and "round 0: prompt" in result.stderr
    assert not (tmp_path / "out.json").exists()


def test_a_differing_instance_is_refused(tmp_path: Path) -> None:
    src = _fake_run(tmp_path, "--seed", "1", "--n", "1")  # minted
    _edit_first_instance_param(src)  # what re-minting would no longer draw
    result = _cli("rescore", str(src), "--out", str(tmp_path / "out.json"))
    assert result.exit_code == 2
    # The edited instance is answered but not planned; the planned one is not answered.
    assert ": instance 1 -> 0" in result.stderr and ": instance 0 -> 1" in result.stderr
    assert not (tmp_path / "out.json").exists()


def test_a_run_in_another_order_is_carried_over(tmp_path: Path) -> None:
    """A run's order is not part of the task (R185, amended): each record intact, reordered."""
    src = _fake_run(tmp_path, "--seed", "1", "--n", "1")
    data = json.loads(src.read_text(encoding="utf-8"))
    data["records"].reverse()
    src.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out = tmp_path / "out.json"
    result = _cli("rescore", str(src), "--out", str(out))
    assert result.exit_code == 0, result.output
    new = RunResult.load(out)
    assert [r.instance for r in new.records] == [r.instance for r in RunResult.load(src).records]


def test_a_repeated_instance_counts_each_copy(tmp_path: Path) -> None:
    """The fixture plan repeats instances: one copy of a repeated one replaced by another whole
    record leaves every record self-consistent but the multiset of instances different."""
    src = _fake_run(tmp_path, "--fixture-params")
    data = json.loads(src.read_text(encoding="utf-8"))
    records = data["records"]
    keys = [json.dumps(r["instance"], sort_keys=True) for r in records]
    repeated = next(i for i, key in enumerate(keys) if keys.count(key) > 1)
    other = next(i for i, key in enumerate(keys) if key != keys[repeated])
    records[repeated] = records[other]
    src.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(RescoreRefused) as refused:
        rescore(RunResult.load(src), src)
    assert {m.field for m in refused.value.moves} == {"instance"}
    # One copy short of the repeated instance, one too many of the other.
    assert sorted(m.after - m.before for m in refused.value.moves) == [-1, 1]


def test_every_difference_is_listed(tmp_path: Path) -> None:
    src = _fake_run(tmp_path, *FEW)
    _flip_first_satisfied(src)
    data = json.loads(src.read_text(encoding="utf-8"))
    data["records"][-1]["prompt"] += " "
    src.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(RescoreRefused) as refused:
        rescore(RunResult.load(src), src)
    assert {move.field for move in refused.value.moves} == {"satisfied", "score", "prompt"}
    assert refused.value.moves[0].where.startswith("#0 ")


def test_repair_prompts_come_from_the_recomputed_reports(tmp_path: Path) -> None:
    src = _fake_run(tmp_path, "--seed", "1", "--n", "1", "--limit", "6", "--repair-rounds", "1")
    assert any(r.repairs for r in RunResult.load(src).records)
    out = tmp_path / "out.json"
    result = _cli("rescore", str(src), "--out", str(out))
    assert result.exit_code == 0, result.output
    data = json.loads(src.read_text(encoding="utf-8"))
    record = next(r for r in data["records"] if r["repairs"])
    record["repairs"][0]["prompt"] += " "
    src.write_text(json.dumps(data, indent=2), encoding="utf-8")
    refused = _cli("rescore", str(src), "--out", str(tmp_path / "again.json"))
    assert refused.exit_code == 2 and "repair 1: prompt" in refused.stderr


def test_each_sample_is_regraded(tmp_path: Path) -> None:
    src = _fake_run(tmp_path, *FEW, "--samples", "2")
    out = tmp_path / "out.json"
    assert _cli("rescore", str(src), "--out", str(out)).exit_code == 0
    assert len(RunResult.load(out).records) == len(RunResult.load(src).records)


def test_rescored_seeds_pool(tmp_path: Path) -> None:
    outs = []
    for seed in ("1", "2"):
        src = _fake_run(tmp_path, "--seed", seed, "--n", "1", name=f"s{seed}.json")
        out = tmp_path / f"r{seed}.json"
        assert _cli("rescore", str(src), "--out", str(out)).exit_code == 0
        outs.append(RunResult.load(out))
    assert len(pool(outs)) == 1


def test_an_existing_out_or_the_source_itself_is_refused(tmp_path: Path) -> None:
    src = _fake_run(tmp_path, *FEW)
    before = src.read_bytes()
    assert _cli("rescore", str(src), "--out", str(src)).exit_code == 2
    taken = tmp_path / "taken.json"
    taken.write_text("{}", encoding="utf-8")
    assert _cli("rescore", str(src), "--out", str(taken)).exit_code == 2
    assert taken.read_text(encoding="utf-8") == "{}"
    assert src.read_bytes() == before


HEADLINE_SHAPES = {
    "chronogram": ("--suite", "chronogram"),
    "constraints-hard": ("--level", "hard"),
    "lipograms": ("--suite", "lipograms"),
    "lipograms-length": ("--suite", "lipograms", "--ladder", "length"),
    "vigilance": ("--suite", "vigilance"),
}


@pytest.mark.parametrize("args", HEADLINE_SHAPES.values(), ids=HEADLINE_SHAPES.keys())
def test_each_headline_suite_is_carried_over(tmp_path: Path, args: tuple[str, ...]) -> None:
    src = _fake_run(tmp_path, "--n", "1", *args)
    old = RunResult.load(src)
    new = rescore(old, src)
    assert [_verdicts(r) for r in new.records] == [_verdicts(r) for r in old.records]
    assert new.manifest.word_source == old.manifest.word_source
    # Made at this checkout: the suite it re-checks is the one it ran (R183, R185).
    assert fingerprint(new.manifest) == fingerprint(old.manifest)


OTHER_SHAPES = {
    "compose2": ("--compose", "2"),
    "transforms": ("--suite", "transforms"),
    "turns": ("--suite", "turns"),
    "positions": ("--suite", "positions"),
}


@pytest.mark.parametrize("args", OTHER_SHAPES.values(), ids=OTHER_SHAPES.keys())
def test_other_suites_are_carried_over(tmp_path: Path, args: tuple[str, ...]) -> None:
    src = _fake_run(tmp_path, "--n", "1", *args)
    old = RunResult.load(src)
    new = rescore(old, src)
    assert [_verdicts(r) for r in new.records] == [_verdicts(r) for r in old.records]


def test_a_moved_later_turn_is_refused(tmp_path: Path) -> None:
    src = _fake_run(tmp_path, "--n", "1", "--suite", "turns")
    data = json.loads(src.read_text(encoding="utf-8"))
    turn = next(r for r in data["records"] if r.get("later_turns"))["later_turns"][0]
    turn["prompt"] += " "
    src.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(RescoreRefused) as refused:
        rescore(RunResult.load(src), src)
    assert [(m.where.split()[-2:], m.field) for m in refused.value.moves] == [
        (["turn", "2"], "prompt")
    ]


def test_a_replayed_run_is_not_supported(tmp_path: Path) -> None:
    src = _fake_run(tmp_path, *FEW, "--repair-rounds", "1")
    replayed = _fake_run(
        tmp_path,
        *FEW,
        "--repair-rounds",
        "1",
        "--first-answers",
        str(src),
        name="replayed.json",
    )
    result = _cli("rescore", str(replayed), "--out", str(tmp_path / "out.json"))
    assert result.exit_code == 2 and "first_answers_from" in result.stderr
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("suite", ["chronogram", "lipograms"])
def test_a_differing_suite_definition_is_refused(tmp_path: Path, suite: str) -> None:
    """The lexicon digest inside a suite's constants: the suite the installed bench defines is
    not the one the run answered (controller ruling on R185)."""
    src = _fake_run(tmp_path, "--n", "1", "--suite", suite)
    field = f"{suite.removesuffix('s')}_constants"
    data = json.loads(src.read_text(encoding="utf-8"))
    data["manifest"][field]["lexicon_sha256"]["en"] = "0" * 64
    src.write_text(json.dumps(data, indent=2), encoding="utf-8")
    result = _cli("rescore", str(src), "--out", str(tmp_path / "out.json"))
    assert result.exit_code == 2 and f"manifest: {field} " in result.stderr
    assert not (tmp_path / "out.json").exists()


def test_a_differing_word_source_digest_is_refused(tmp_path: Path) -> None:
    """A constraints suite records its lexicon only in `word_source` (no `*_constants`): from
    R184's digest form on, it is compared like any suite field (final review I1)."""
    src = _fake_run(tmp_path, "--n", "1")
    data = json.loads(src.read_text(encoding="utf-8"))
    stored = data["manifest"]["word_source"]
    assert stored.startswith("graded_words:sha256=")
    head, digest = stored.split("=", 1)
    data["manifest"]["word_source"] = f"{head}={'1' if digest[0] == '0' else '0'}{digest[1:]}"
    src.write_text(json.dumps(data, indent=2), encoding="utf-8")
    result = _cli("rescore", str(src), "--out", str(tmp_path / "out.json"))
    assert result.exit_code == 2 and "manifest: word_source " in result.stderr
    assert not (tmp_path / "out.json").exists()


def test_a_legacy_word_source_is_not_compared(tmp_path: Path) -> None:
    """A pre-R184 run's `word_source` names a release (`==`); its new form is expected."""
    src = _fake_run(tmp_path, "--n", "1")
    data = json.loads(src.read_text(encoding="utf-8"))
    tail = data["manifest"]["word_source"].split(":", 2)[2]
    data["manifest"]["word_source"] = f"denckring-en-data==0.4.0:{tail}"
    src.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out = tmp_path / "out.json"
    result = _cli("rescore", str(src), "--out", str(out))
    assert result.exit_code == 0, result.output
    assert RunResult.load(out).manifest.word_source != data["manifest"]["word_source"]


def test_an_instance_that_no_longer_renders_is_refused_and_listed(tmp_path: Path) -> None:
    """A stored positions target that is not its drawn words: rendering raises, which is a
    listed move, not a traceback (final review I3)."""
    src = _fake_run(tmp_path, "--n", "1", "--suite", "positions")

    def retarget(record: dict[str, Any]) -> None:
        params = record["instance"]["params"]
        params["target"] = "z" * len(params["target"])  # a valid rung, but not drawn words

    _edit(src, retarget)
    result = _cli("rescore", str(src), "--out", str(tmp_path / "out.json"))
    assert result.exit_code == 2, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "round 0: prompt" in result.stderr and "<error: " in result.stderr
    assert "nothing written" in result.stderr
    assert not (tmp_path / "out.json").exists()


def test_a_remaining_value_error_is_reported_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _fake_run(tmp_path, *FEW)

    def broken(result: RunResult, source: Path) -> RunResult:
        raise ValueError("something unforeseen")

    monkeypatch.setattr("denckring_bench.rescore.rescore_run", broken)
    result = _cli("rescore", str(src), "--out", str(tmp_path / "out.json"))
    assert result.exit_code == 2
    assert "error: " in result.stderr and "something unforeseen" in result.stderr
    assert not (tmp_path / "out.json").exists()


def test_a_regrading_error_is_a_move() -> None:
    """A re-check that raises (`ValueError`, denckring's `InvalidParams`) is a `reports` move."""
    from denckring import InvalidParams

    from denckring_bench.rescore import _checked

    moves: list[Any] = []

    def raises() -> Any:
        raise InvalidParams("x", "bad parameter")

    assert _checked("#0 x round 0", "reports", 1, moves, raises) is None
    assert [(m.field, m.after) for m in moves] == [
        ("reports", "<error: Invalid parameters for procedure 'x': bad parameter>")
    ]


def test_installed_record_metadata_is_taken_and_noted(tmp_path: Path) -> None:
    """`row_external_proof` (and `family`) come from the installed pool: a change is printed
    and counted, not refused (R185, amended 2026-10-15)."""
    src = _fake_run(tmp_path, "--n", "1")
    data = json.loads(src.read_text(encoding="utf-8"))
    first = data["records"][0]
    installed = first["row_external_proof"]
    first["row_external_proof"] = not installed
    src.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out = tmp_path / "out.json"
    result = _cli("rescore", str(src), "--out", str(out))
    assert result.exit_code == 0, result.output
    pid = first["instance"]["procedure_id"]
    assert f"note: #0 {pid} row_external_proof {not installed} -> {installed}" in result.stdout
    assert "1 record note" in result.stdout
    assert RunResult.load(out).records[0].row_external_proof is installed
