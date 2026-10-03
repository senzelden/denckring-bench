"""The shared letter metrics (spec D11): the frequency table, the Poisson interval, hits per 100
words and the avoidance ratio, and where a lipogram run reports them."""

import math
import tomllib
from pathlib import Path
from string import ascii_lowercase

import pytest
from denckring import Report, Violation, check
from test_lipograms import _run
from typer.testing import CliRunner

from denckring_bench import cli as cli_module
from denckring_bench.cli import app
from denckring_bench.fakes import stray_letter_fake, witness_fake
from denckring_bench.letters import (
    LETTERS_METRIC,
    LetterAvoidance,
    expected_hits,
    forbidden_hits,
    letter_frequencies,
    letter_frequencies_version,
    letters_read,
    poisson_interval,
)
from denckring_bench.lipograms import FORBIDDEN_LETTER, LETTERS, PROCEDURE_ID
from denckring_bench.manifest import Aggregates
from denckring_bench.mint import Instance
from denckring_bench.templates import data_dir

# --- the table ---------------------------------------------------------------------------------


def _table() -> dict[str, object]:
    text = data_dir().joinpath("letter_frequencies.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)


def test_the_table_cites_a_published_source_and_year() -> None:
    table = _table()
    assert table["lang"] == "en"
    assert isinstance(table["source"], str) and table["source"].strip()
    assert isinstance(table["year"], int) and 1900 <= table["year"] <= 2100


def test_the_frequencies_cover_a_to_z_and_sum_to_about_one() -> None:
    frequencies = letter_frequencies()
    assert sorted(frequencies) == list(ascii_lowercase)
    assert math.fsum(frequencies.values()) == pytest.approx(1, abs=1e-3)
    assert set(LETTERS) <= set(frequencies), "every letter a lipogram can forbid has a frequency"


def test_expected_hits_are_letters_times_the_summed_frequency() -> None:
    frequencies = letter_frequencies()
    assert expected_hits(1000, "et") == pytest.approx(1000 * (frequencies["e"] + frequencies["t"]))
    assert expected_hits(0, "e") == 0


# --- the checker the metrics read ----------------------------------------------------------------


def test_the_checker_reports_the_letters_it_read_and_its_hits() -> None:
    """`letters_read` and `forbidden_hits` read the lipogram checker as the suite calls it: every
    letter folded (an accent one letter, `ß` two), no digit or mark, and one violation per hit."""
    report = check(PROCEDURE_ID, "Ab, cd! 12 é ß tt", lang="en", forbidden="t")
    assert letters_read(report) == 2 + 2 + 1 + 2 + 2
    assert forbidden_hits(report) == 2 == report.metrics["hits"]
    assert {v.rule for v in report.violations} == {FORBIDDEN_LETTER}


def test_a_report_without_the_letters_metric_is_an_error() -> None:
    bare = Report(procedure=PROCEDURE_ID, satisfied=True, score=1.0, violations=[], metrics={})
    with pytest.raises(ValueError, match=LETTERS_METRIC):
        letters_read(bare)


# --- the Poisson interval ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("count", "low", "high"),
    # Garwood's exact 95% limits, as tabulated (e.g. Ulm 1990, Am. J. Epidemiol. 131(2)).
    [(0, 0.0, 3.689), (1, 0.0253, 5.572), (10, 4.795, 18.390), (100, 81.36, 121.63)],
)
def test_the_interval_is_garwoods(count: int, low: float, high: float) -> None:
    found = poisson_interval(count)
    assert found == pytest.approx((low, high), abs=2e-3, rel=1e-4)


def test_the_interval_holds_the_count_and_widens_with_confidence() -> None:
    for count in (1, 7, 119, 4000):
        low, high = poisson_interval(count)
        assert low < count < high
        wider = poisson_interval(count, confidence=0.99)
        assert wider[0] < low and wider[1] > high
    with pytest.raises(ValueError):
        poisson_interval(-1)


# --- the metrics --------------------------------------------------------------------------------


def _answer(hits: int, letters: int) -> Report:
    found = [
        Violation(rule=FORBIDDEN_LETTER, offset=i, found="e", expected="no e") for i in range(hits)
    ]
    return Report(
        procedure=PROCEDURE_ID, satisfied=not hits, score=1 - hits / letters, violations=found,
        metrics={LETTERS_METRIC: float(letters), "hits": float(hits)},
    )  # fmt: skip


def test_the_ratio_is_zero_at_chance_and_one_without_hits() -> None:
    letters = 10_000
    chance = round(expected_hits(letters, "e"))
    ignored = LetterAvoidance.from_answers([(_answer(chance, letters), "e", 2000)])
    assert ignored.avoidance_ratio == pytest.approx(0, abs=1e-3)
    clean = LetterAvoidance.from_answers([(_answer(0, letters), "e", 2000)])
    assert clean.avoidance_ratio == 1 and clean.hits_per_100_words == 0


def test_the_metrics_pool_every_answer_passed_or_failed() -> None:
    """Sums over all answers before dividing, so a passed answer's words and expected hits count
    (unlike `mean_forbidden_hits`), and a long answer weighs more than a short one."""
    answers = [(_answer(0, 900), "e", 200), (_answer(6, 300), "t", 100)]
    metrics = LetterAvoidance.from_answers(answers)
    assert (metrics.answers, metrics.hits, metrics.words) == (2, 6, 300)
    assert metrics.hits_per_100_words == pytest.approx(2.0)
    expected = expected_hits(900, "e") + expected_hits(300, "t")
    assert metrics.expected_hits == pytest.approx(expected)
    assert metrics.avoidance_ratio == pytest.approx(1 - 6 / expected)
    low, high = poisson_interval(6)
    assert metrics.hits_per_100_words_low == pytest.approx(100 * low / 300)
    assert metrics.hits_per_100_words_high == pytest.approx(100 * high / 300)


def test_no_answers_give_no_rates() -> None:
    metrics = LetterAvoidance.from_answers([])
    assert metrics.hits_per_100_words is None and metrics.avoidance_ratio is None
    assert metrics.hits_per_100_words_low is None and metrics.hits_per_100_words_high is None


# --- the run ------------------------------------------------------------------------------------


def test_a_lipogram_run_reports_them_over_its_scored_round_0_answers() -> None:
    result = _run(stray_letter_fake, n=2, repair_rounds=1)
    metrics = result.aggregates.letter_avoidance
    assert metrics is not None
    scored = [r for r in result.records if r.report is not None]
    assert metrics.answers == len(scored) > 0
    assert metrics.hits == sum(forbidden_hits(r.report) for r in scored if r.report)
    assert metrics.words == sum(r.length.words for r in scored if r.length)
    expected = sum(
        expected_hits(letters_read(r.report), r.instance.params["forbidden"])
        for r in scored
        if r.report is not None and isinstance(r.instance, Instance)
    )
    assert metrics.expected_hits == pytest.approx(expected)
    assert result.manifest.letter_frequencies_version == letter_frequencies_version()


def test_a_passing_run_has_ratio_one() -> None:
    metrics = _run(witness_fake, n=2).aggregates.letter_avoidance
    assert metrics is not None and metrics.hits == 0 and metrics.avoidance_ratio == 1


def test_the_aggregate_round_trips() -> None:
    aggregates = _run(stray_letter_fake).aggregates
    loaded = Aggregates.model_validate_json(aggregates.model_dump_json())
    assert loaded.letter_avoidance == aggregates.letter_avoidance


def test_the_summary_prints_hits_per_100_words_and_the_ratio(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = _run(stray_letter_fake)
    metrics = result.aggregates.letter_avoidance
    assert metrics is not None
    cli_module._summary(result, tmp_path / "result.json")
    out = capsys.readouterr().out
    assert f"forbidden letters per 100 words={metrics.hits_per_100_words:.3f}" in out
    assert f"avoidance ratio={metrics.avoidance_ratio:.3f}" in out
    assert f"{metrics.hits} in {metrics.words} words" in out


def test_a_constraints_summary_prints_no_letter_line(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "per 100 words" not in result.output and "avoidance ratio" not in result.output
