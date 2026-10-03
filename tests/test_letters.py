"""The shared letter metrics (spec D11): the frequency table, the Poisson interval, hits per 100
words and the avoidance ratio, and where a lipogram run reports them."""

import json
import math
import tomllib
from pathlib import Path
from string import ascii_lowercase
from typing import Any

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
    table_version,
)
from denckring_bench.lipograms import FORBIDDEN_LETTER, LETTERS, PROCEDURE_ID
from denckring_bench.manifest import Aggregates, RunResult
from denckring_bench.mint import Instance
from denckring_bench.stats import poisson_interval, ratio_interval, wilson_interval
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


def test_the_version_is_the_tables_content_not_its_comments() -> None:
    """Ruling R90: a comment, blank line or reordering leaves the version; a value moves it."""
    text = data_dir().joinpath("letter_frequencies.toml").read_text(encoding="utf-8")
    assert letter_frequencies_version() == table_version(text)
    commented = "# a new comment\n\n" + text.replace("year = 2000", "year = 2000  # note")
    assert table_version(commented) == table_version(text)
    lines = text.splitlines()
    first, second = lines.index("a = 0.08167"), lines.index("b = 0.01492")
    lines[first], lines[second] = lines[second], lines[first]
    assert table_version("\n".join(lines)) == table_version(text)
    assert table_version(text.replace("a = 0.08167", "a = 0.08168")) != table_version(text)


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


@pytest.mark.parametrize("value", [10.5, 0.25, -1.0])
def test_a_letters_metric_that_is_no_count_is_refused_not_rounded(value: float) -> None:
    """Ruling R91."""
    odd = Report(
        procedure=PROCEDURE_ID, satisfied=True, score=1.0, violations=[],
        metrics={LETTERS_METRIC: value},
    )  # fmt: skip
    with pytest.raises(ValueError, match="no count"):
        letters_read(odd)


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
    assert metrics.hits_per_100_words_poisson_low == pytest.approx(100 * low / 300)
    assert metrics.hits_per_100_words_poisson_high == pytest.approx(100 * high / 300)
    by_answer = ratio_interval([0, 6], [200, 100])
    assert by_answer is not None
    # Ruling R99: the wider of the answer-level and Garwood's.
    rate = (min(by_answer[0], low / 300), max(by_answer[1], high / 300))
    assert metrics.hits_per_100_words_low == pytest.approx(max(0, 100 * rate[0]))
    assert metrics.hits_per_100_words_high == pytest.approx(100 * rate[1])
    share = ratio_interval([0, 6], [expected_hits(900, "e"), expected_hits(300, "t")])
    assert share is not None
    share = (min(share[0], low / expected), max(share[1], high / expected))
    assert metrics.avoidance_ratio_low == pytest.approx(1 - share[1])
    assert metrics.avoidance_ratio_high == pytest.approx(min(1, 1 - share[0]))


def test_the_intervals_are_clipped_to_their_range() -> None:
    """A rate never below 0, a ratio never above 1, even when the delta method crosses them."""
    answers = [(_answer(5, 900), "e", 200)] + [(_answer(0, 900), "e", 200)] * 3
    metrics = LetterAvoidance.from_answers(answers)
    assert metrics.hits_per_100_words_low == 0
    assert metrics.avoidance_ratio_high == 1


def test_no_answers_give_no_rates() -> None:
    metrics = LetterAvoidance.from_answers([])
    assert metrics.hits_per_100_words is None and metrics.avoidance_ratio is None
    assert metrics.hits_per_100_words_low is None and metrics.hits_per_100_words_high is None
    assert metrics.hits_per_100_words_poisson_low is None
    one = LetterAvoidance.from_answers([(_answer(1, 900), "e", 200)])
    assert one.hits_per_100_words_poisson_low is not None
    # Ruling R99: one answer has no answer-level interval, so Garwood's alone.
    assert (one.hits_per_100_words_low, one.hits_per_100_words_high) == (
        one.hits_per_100_words_poisson_low,
        one.hits_per_100_words_poisson_high,
    )
    low, high = poisson_interval(1)
    expected = expected_hits(900, "e")
    assert (one.avoidance_ratio_low, one.avoidance_ratio_high) == pytest.approx(
        (1 - high / expected, 1 - low / expected)
    )


def test_no_hits_leave_an_interval_of_garwoods_width_not_zero() -> None:
    """Ruling R99: with no hit the answers do not spread, so the answer-level interval is
    0 to 0; the reported one still reaches Garwood's 3.689 / words, as the ratio's reaches
    below 1."""
    answers = [(_answer(0, 900), "e", 200), (_answer(0, 1800), "e", 400)]
    metrics = LetterAvoidance.from_answers(answers)
    assert ratio_interval([0, 0], [200, 400]) == (0.0, 0.0)
    assert metrics.hits_per_100_words_low == 0
    assert metrics.hits_per_100_words_high == pytest.approx(100 * -math.log(0.025) / 600)
    assert metrics.avoidance_ratio_high == 1
    assert metrics.avoidance_ratio_low == pytest.approx(
        1 - -math.log(0.025) / metrics.expected_hits
    )


def test_hits_spread_evenly_get_garwoods_interval_and_clustered_ones_the_answers() -> None:
    """Ruling R99: hits exactly proportional to words have no spread (a zero-width answer-level
    interval), so Garwood's bounds it; hits piled in one answer spread wider than Garwood's."""
    even = LetterAvoidance.from_answers([(_answer(1, 450), "e", 100), (_answer(2, 900), "e", 200)])
    low, high = poisson_interval(3)
    assert (even.hits_per_100_words_low, even.hits_per_100_words_high) == pytest.approx(
        (100 * low / 300, 100 * high / 300)
    )
    piled = [(_answer(0, 450), "e", 100), (_answer(12, 450), "e", 100)]
    clustered = LetterAvoidance.from_answers(piled)
    by_answer = ratio_interval([0, 12], [100, 100])
    assert by_answer is not None and by_answer[1] > poisson_interval(12)[1] / 200
    assert clustered.hits_per_100_words_high == pytest.approx(100 * by_answer[1])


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


def test_a_lipogram_run_carries_the_wilson_interval_on_pass_at_1() -> None:
    """Ruling R92: over the scored instances `pass_at_1` is over."""
    for fake in (stray_letter_fake, witness_fake):
        result = _run(fake, n=2)
        agg = result.aggregates
        passes = round((agg.pass_at_1 or 0) * agg.scored)
        assert (agg.pass_at_1_low, agg.pass_at_1_high) == wilson_interval(passes, agg.scored)


def _without(data: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if k not in keys}


_NEW_AGGREGATES = ("letter_avoidance", "pass_at_1_low", "pass_at_1_high")


def test_old_lipogram_aggregates_load_without_the_new_keys() -> None:
    """Results written before spec D11 lack them: they load as `None`, are not recomputed, and
    stay absent when written again."""
    result = _run(stray_letter_fake)
    data = json.loads(result.model_dump_json())
    old = {**data, "aggregates": _without(data["aggregates"], _NEW_AGGREGATES)}
    old["manifest"] = _without(data["manifest"], ("letter_frequencies_version",))
    loaded = RunResult.model_validate(old)
    assert loaded.aggregates.letter_avoidance is None and loaded.aggregates.pass_at_1_low is None
    assert loaded.manifest.letter_frequencies_version is None
    again = json.loads(loaded.model_dump_json())
    assert not set(_NEW_AGGREGATES) & set(again["aggregates"])
    bare = Aggregates.model_validate(old["aggregates"])
    assert bare.letter_avoidance is None and bare.pass_at_1_high is None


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
    low, high = result.aggregates.pass_at_1_low, result.aggregates.pass_at_1_high
    assert low is not None and high is not None
    assert f"pass@1 95% Wilson interval={low:.3f}-{high:.3f}" in out


def test_a_constraints_summary_prints_no_letter_line(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "per 100 words" not in result.output and "avoidance ratio" not in result.output
    assert "Wilson" not in result.output
