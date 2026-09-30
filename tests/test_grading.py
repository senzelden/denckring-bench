"""Grading with a word floor (plan 2026-09-30, Task C; spec D5): the checker's `Report` stays
untouched, the bench adds a length verdict, and pass, score, repair and the aggregates use both."""

import json
from pathlib import Path

import pytest
from denckring import check

from denckring_bench.fakes import MISS_EVERY, witness_fake
from denckring_bench.levels import levels_version
from denckring_bench.manifest import Aggregates, InstanceRecord, RunResult, passed
from denckring_bench.mint import Instance, mint, mintable_pool
from denckring_bench.models import FakeModel, SamplingParams
from denckring_bench.prompts import is_feedback, render_prompt
from denckring_bench.run import plan_instances, run, run_instance
from denckring_bench.taxonomy import failure_class
from denckring_bench.tiers import Row

PARAMS = SamplingParams(max_tokens=64)
PRE_REPAIR = Path(__file__).parent / "data" / "pre-repair-result.json"


def _row(pid: str) -> Row:
    rows, _ = mintable_pool("en")
    return next(r for r in rows if r.procedure_id == pid)


def _words(count: int) -> str:
    return " ".join(["we"] * count)


#: `single_sentence` is open and parameterless: its checker accepts any one sentence, so
#: length and checker verdicts can be set independently.
LONG = f"```\n{_words(120)}.\n```"
SHORT = f"```\n{_words(40)}.\n```"
TWO_SENTENCES = f"```\n{_words(60)}. {_words(60)}.\n```"


@pytest.fixture(scope="module")
def instance() -> Instance:
    minted = mint("single_sentence", "en", 1, "medium")
    assert minted.word_floor == 100
    return minted


def _record(instance: Instance, answer: str, *, rounds: int = 0) -> InstanceRecord:
    model = FakeModel(lambda prompt: answer)
    return run_instance(instance, _row(instance.procedure_id), model, PARAMS, repair_rounds=rounds)


def test_a_missed_floor_fails_an_answer_the_checker_passes(instance: Instance) -> None:
    record = _record(instance, SHORT)
    assert record.report is not None and record.report.satisfied  # the Report is untouched
    assert record.length is not None
    assert (record.length.words, record.length.floor, record.length.met) == (40, 100, False)
    assert not passed(record.report, record.length)
    agg = Aggregates.from_records([record])
    assert (agg.pass_at_1, agg.score_at_1, agg.checker_pass_at_1) == (0.0, 0.4, 1.0)
    assert agg.violation_rules == {"below_word_floor": 1}
    assert agg.failure_classes == {"length": 1}


def test_a_met_floor_leaves_the_checkers_verdict(instance: Instance) -> None:
    good, bad = _record(instance, LONG), _record(instance, TWO_SENTENCES)
    assert good.length is not None and good.length.met and passed(good.report, good.length)
    assert bad.length is not None and bad.length.met and not passed(bad.report, bad.length)
    agg = Aggregates.from_records([good, bad])
    assert agg.length_met_rate == 1.0
    assert "below_word_floor" not in agg.violation_rules
    assert agg.pass_at_1 == agg.checker_pass_at_1 == 0.5


def test_length_and_checker_failures_stay_apart(instance: Instance) -> None:
    records = [_record(instance, a) for a in (LONG, SHORT, TWO_SENTENCES, "")]
    agg = Aggregates.from_records(records)
    assert agg.length_met_rate == pytest.approx(2 / 3)
    assert agg.pass_at_1 == pytest.approx(1 / 3)
    assert agg.checker_pass_at_1 == pytest.approx(2 / 3)
    # `by_length` is the checker's own verdict, split by the length verdict.
    assert {k: (b.scored, b.pass_at_1) for k, b in agg.by_length.items()} == {
        "met": (2, 0.5),
        "missed": (1, 1.0),
        "unscored": (0, None),
    }
    rule = next(v.rule for v in records[2].report.violations)  # type: ignore[union-attr]
    assert agg.failure_classes == {"length": 1, failure_class(rule): 1}
    assert set(agg.by_shape) == {"open"} and set(agg.by_level_proof) == {"construction"}


def test_an_unscored_floored_answer_has_no_length_verdict(instance: Instance) -> None:
    record = _record(instance, "")
    assert record.report is None and record.length is None
    agg = Aggregates.from_records([record])
    assert agg.length_met_rate is None
    assert set(agg.by_length) == {"unscored"}


def test_a_shaped_row_at_hard_has_no_floor_and_no_verdict() -> None:
    shaped = mint("heterogram", "en", 1, "hard")
    assert shaped.word_floor is None
    record = _record(shaped, "```\nMr Jock, TV quiz PhD, bags few lynx\n```")
    assert record.length is None and passed(record.report, record.length)
    assert set(Aggregates.from_records([record]).by_length) == {"no_floor"}


# --- repair ---------------------------------------------------------------------------------


def test_a_missed_floor_is_repaired_with_the_floor_and_the_count(instance: Instance) -> None:
    def respond(prompt: str) -> str:
        return LONG if is_feedback(prompt) else SHORT

    model = FakeModel(respond)
    record = run_instance(instance, _row("single_sentence"), model, PARAMS, repair_rounds=2)
    assert len(record.repairs) == 1, "the chain ends once the bench passes the answer"
    feedback = record.repairs[0].prompt
    assert '- rule below_word_floor, found "40 words", expected "at least 100 words"' in feedback
    assert "Score: 0.400" in feedback
    repaired = record.repairs[0]
    assert repaired.length is not None and repaired.length.met
    agg = Aggregates.from_records([record], repair_rounds=2)
    assert agg.repair_at_k == agg.repair_at_k_strict == [0.0, 1.0, 1.0]


def test_a_repair_must_meet_the_floor_too(instance: Instance) -> None:
    record = _record(instance, SHORT, rounds=2)
    assert len(record.repairs) == 2
    assert all(a.report is not None and a.report.satisfied for a in record.repairs)
    assert all(a.length is not None and not a.length.met for a in record.repairs)
    agg = Aggregates.from_records([record], repair_rounds=2)
    assert agg.repair_at_k == [0.0, 0.0, 0.0]


# --- runs and manifests ---------------------------------------------------------------------


def test_a_run_records_its_level_floor_and_levels_version() -> None:
    rows, excluded = mintable_pool("en")
    plan = plan_instances(rows, lang="en", seed=2, n=1, origin="minted", level="hard")
    result = run(
        rows, witness_fake(plan), PARAMS, lang="en", seed=2, n=1, origin="minted",
        limit=None, excluded=excluded, level="hard",
    )  # fmt: skip
    m = result.manifest
    assert (m.level, m.word_floor, m.levels_version) == ("hard", 300, levels_version())
    assert all(r.instance.level == "hard" for r in result.records)
    assert all(r.level_proof is not None and r.row_shape is not None for r in result.records)
    agg = result.aggregates
    # The witness fake meets every floor but every MISS_EVERY-th; both kinds must be present.
    assert agg.by_length["met"].scored > 0 and agg.by_length["missed"].scored > 0
    floored = [r for r in result.records if r.instance.word_floor is not None]
    missed = [r for r in floored if r.length is not None and not r.length.met]
    assert len(missed) == -(-len(floored) // MISS_EVERY)
    assert agg.violation_rules["below_word_floor"] == len(missed)
    # Every witnessed answer that met its floor passes: the witnesses are the D4 evidence.
    assert all(passed(r.report, r.length) for r in floored if r not in missed)


def test_an_easy_run_is_unchanged_by_levels() -> None:
    rows, excluded = mintable_pool("en")
    model = FakeModel(lambda p: "```\nA plain little text.\n```")
    result = run(
        rows, model, PARAMS, lang="en", seed=2, n=1, origin="minted", limit=None,
        excluded=excluded,
    )  # fmt: skip
    assert (result.manifest.level, result.manifest.word_floor) == ("easy", None)
    assert all(r.length is None and r.level_proof is None for r in result.records)
    agg = result.aggregates
    assert (agg.pass_at_1, agg.score_at_1) == (agg.checker_pass_at_1, agg.checker_score_at_1)
    assert agg.length_met_rate is None and set(agg.by_length) == {"no_floor"}
    assert agg.by_level_proof == {}
    assert set(agg.by_shape) == {"open", "shaped"}


def test_a_fixture_run_is_easy_only() -> None:
    rows, excluded = mintable_pool("en")
    with pytest.raises(ValueError, match="easy"):
        run(
            rows, FakeModel(lambda p: ""), PARAMS, lang="en", seed=0, n=1, origin="fixture",
            limit=1, excluded=excluded, level="medium",
        )  # fmt: skip


def test_a_result_written_before_levels_loads_as_easy_without_floors() -> None:
    raw = json.loads(PRE_REPAIR.read_text(encoding="utf-8"))
    assert "level" not in raw["manifest"] and "length" not in raw["records"][0]
    assert "by_length" not in raw["aggregates"]
    result = RunResult.load(PRE_REPAIR)
    assert (result.manifest.level, result.manifest.word_floor) == ("easy", None)
    assert result.manifest.levels_version is None
    assert all(r.instance.level == "easy" and r.length is None for r in result.records)
    agg = result.aggregates
    assert agg.checker_pass_at_1 == agg.pass_at_1 and agg.checker_score_at_1 == agg.score_at_1
    assert agg.length_met_rate is None and set(agg.by_length) == {"no_floor"}
    assert (agg.by_shape, agg.by_level_proof) == ({}, {})
    bare = Aggregates.model_validate(raw["aggregates"])
    assert bare.checker_pass_at_1 == bare.pass_at_1


def test_every_minted_prompt_at_every_level_is_answerable_by_its_witness_fake() -> None:
    rows, _ = mintable_pool("en")
    for level in ("medium", "hard"):
        plan = plan_instances(rows, lang="en", seed=9, n=2, origin="minted", level=level)
        fake = witness_fake(plan)
        for planned in plan:
            answer = fake.complete(render_prompt(planned), params=PARAMS).text
            assert "```" in answer
            text = answer.split("```")[1]
            report = check(planned.procedure_id, text, lang="en", **planned.params)
            assert report.satisfied or planned.word_floor is not None, planned.procedure_id


def test_the_witness_fake_cuts_its_chosen_answers_even_when_prompts_repeat() -> None:
    """At n > 1 a parameterless row renders one prompt per index; each keeps its own answer."""
    rows, excluded = mintable_pool("en")
    plan = plan_instances(rows, lang="en", seed=1, n=3, origin="minted", level="hard")
    result = run(
        rows, witness_fake(plan), PARAMS, lang="en", seed=1, n=3, origin="minted",
        limit=None, excluded=excluded, level="hard",
    )  # fmt: skip
    floored = [r for r in result.records if r.instance.word_floor is not None]
    missed = [r for r in floored if r.length is not None and not r.length.met]
    assert len(missed) == -(-len(floored) // MISS_EVERY)
