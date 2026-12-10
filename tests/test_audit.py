"""The checker audit's sample and score (spec D19, R198-R199)."""

import json
from collections import Counter
from pathlib import Path

import pytest
from denckring import Violation
from test_headline import _fake_path
from typer.testing import CliRunner

from denckring_bench import audit
from denckring_bench.audit import AuditItem, ReaderVerdict
from denckring_bench.cli import app
from denckring_bench.manifest import RunResult


def _runs(tmp_path: Path) -> list[RunResult]:
    """Two models' vigilance and chronogram runs: four (suite, model) cells of real records."""
    paths = [
        _fake_path(tmp_path, 1, model, "--suite", suite)
        for model in ("a", "b")
        for suite in ("vigilance", "chronogram")
    ]
    return [RunResult.load(p) for p in paths]


def _with_verdicts(result: RunResult, verdicts: list[bool]) -> RunResult:
    """`result` with its first records' reports set to `verdicts` (the fake passes them all),
    a failed one with a violation listed (failed by the floor alone, it would be dropped)."""
    records = list(result.records)
    for n, ok in enumerate(verdicts):
        report = records[n].report
        assert report is not None
        stray = [] if ok else [Violation(rule="letter", found="e", expected="", offset=0)]
        changed = report.model_copy(update={"satisfied": ok, "violations": stray})
        records[n] = records[n].model_copy(update={"report": changed})
    return result.model_copy(update={"records": records})


def test_candidates_are_the_judged_answers(tmp_path: Path) -> None:
    result = _runs(tmp_path)[0]
    items = audit.candidates(result)
    assert items and all(i.answer and i.prompt for i in items)
    assert {i.model_id for i in items} == {"a"}
    unscored = result.records[0].model_copy(update={"report": None, "extraction": None})
    fewer = result.model_copy(update={"records": [unscored, *result.records[1:]]})
    assert len(audit.candidates(fewer)) == len(items) - 1


def test_the_draw_spreads_the_quota_over_cells(tmp_path: Path) -> None:
    sample = audit.draw(_runs(tmp_path), {"en": 12})
    cells = Counter((i.suite, i.model_id) for i in sample)
    assert sorted(cells.values()) == [3, 3]  # the chronogram cells are drawn, then dropped
    assert all(i.row != "chronogram" for i in sample)
    assert len({i.id for i in sample}) == 6


def test_the_draw_is_reproducible_and_seeded(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    first = audit.draw(runs, {"en": 6})
    assert first == audit.draw(runs, {"en": 6})
    assert [i.key for i in first] != [i.key for i in audit.draw(runs, {"en": 6}, seed=2)]


def test_a_cell_gives_half_failed_and_half_passed(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    runs[0] = _with_verdicts(runs[0], [False, False, False])
    sample = audit.draw(runs, {"en": 16})
    cell = [i for i in sample if (i.model_id, i.suite) == ("a", "vigilance")]
    assert Counter(i.checker_passed for i in cell) == {False: 2, True: 2}


def test_a_short_kind_is_filled_from_the_other(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    runs[0] = _with_verdicts(runs[0], [False])
    sample = audit.draw(runs, {"en": 16})
    cell = [i for i in sample if (i.model_id, i.suite) == ("a", "vigilance")]
    assert Counter(i.checker_passed for i in cell) == {False: 1, True: 3}


def test_a_language_without_answers_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="de"):
        audit.draw(_runs(tmp_path), {"en": 4, "de": 2})


def _item(n: int, passed: bool, suite: str = "s") -> AuditItem:
    return AuditItem(
        id=f"a{n:03d}",
        suite=suite,
        row="lipogram",
        lang="en",
        model_id="m",
        run_seed=1,
        key="k",
        prompt="p",
        answer="x",
        checker_passed=passed,
        findings=[],
        words=None,
        floor=None,
    )


def test_score_counts_agreement_blind_and_final_without_unsure() -> None:
    sample = [_item(1, True), _item(2, False), _item(3, True), _item(4, False)]
    verdicts = {
        "a001": ReaderVerdict(blind="pass", final="pass"),
        "a002": ReaderVerdict(blind="pass", final="fail"),
        "a003": ReaderVerdict(blind="unsure", final="fail", note="stray letter"),
    }
    result = audit.score(sample, verdicts)
    assert (result.overall.blind_agree, result.overall.blind_judged) == (1, 2)
    assert (result.overall.final_agree, result.overall.final_judged) == (2, 3)
    assert [d.id for d in result.disagreements] == ["a003"]
    assert result.missing == ["a004"]
    assert set(result.by_checker) == {"pass", "fail"}


def test_score_refuses_verdicts_for_unknown_items() -> None:
    with pytest.raises(ValueError, match="a009"):
        audit.score([_item(1, True)], {"a009": ReaderVerdict(blind="pass", final="pass")})


def test_the_commands_write_and_score_a_sample(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, 1, m, "--suite", "vigilance") for m in ("a", "b")]
    out = tmp_path / "sample.json"
    argv = ["audit-sample", *map(str, paths), "--out", str(out), "--quota", "en=4"]
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 0, result.output
    items = json.loads(out.read_text(encoding="utf-8"))["items"]
    assert len(items) == 4
    verdicts = tmp_path / "verdicts.json"
    first = items[0]["id"]
    verdicts.write_text(json.dumps({first: {"blind": "fail", "final": "fail"}}), encoding="utf-8")
    scored = CliRunner().invoke(app, ["audit-score", str(out), str(verdicts)])
    assert scored.exit_code == 0, scored.output
    assert "overall: 1 items" in scored.output
    assert "missing verdicts: 3" in scored.output
    again = CliRunner().invoke(app, argv)
    assert again.exit_code == 2


def test_unreadable_items_are_dropped() -> None:
    assert audit.readable(_item(1, True))
    assert not audit.readable(_item(1, True).model_copy(update={"row": "chronogram"}))
    assert not audit.readable(_item(1, False))  # failed with nothing listed: the floor alone
    finding = audit.Finding(rule="letter", offset=0, found="e", expected=None, note=None)
    assert audit.readable(_item(1, False).model_copy(update={"findings": [finding]}))


def test_dropping_keeps_the_other_items_ids(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    kept = audit.draw(runs, {"en": 12})
    every = audit.draw(runs, {"en": 12}, keep_unreadable=True)
    assert [i for i in every if audit.readable(i)] == kept
    assert len(kept) < len(every)
    assert any(i.row == "chronogram" for i in every)
