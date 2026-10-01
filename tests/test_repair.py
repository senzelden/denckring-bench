"""repair@k (spec D5; rulings R30, R33, R34): violations fed back, FakeModel only, no network."""

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from denckring import Report, Violation, check

from denckring_bench import run as run_module
from denckring_bench.extract import Extraction, ExtractionStatus
from denckring_bench.manifest import (
    Aggregates,
    InstanceRecord,
    Manifest,
    RepairAttempt,
    RunResult,
)
from denckring_bench.mint import Instance, from_fixture, mintable_pool
from denckring_bench.models import (
    FAKE_BACKEND,
    Completion,
    FakeModel,
    ModelCallError,
    SamplingParams,
    Turn,
)
from denckring_bench.prompts import (
    FEEDBACK_TEMPLATE_VERSION,
    is_feedback,
    render_feedback,
    render_format_feedback,
    render_prompt,
)
from denckring_bench.run import run, run_instance
from denckring_bench.tiers import Row, met_cases

PARAMS = SamplingParams(max_tokens=64)
WRONG = "```\nA plain little text.\n```"
LOST_FENCE = "```\na\n```\n```\nb\n```"


def _fenced(text: str) -> str:
    return f"```\n{text}\n```"


@pytest.fixture(scope="module")
def cases() -> list[tuple[Row, Instance, str]]:
    """Fixture instances whose golden text passes and whose `WRONG` answer fails, with the text."""
    rows, _ = mintable_pool("en")
    golden = met_cases("en")
    out: list[tuple[Row, Instance, str]] = []
    for row in rows:
        for instance in from_fixture(row.procedure_id, "en"):
            text = next(
                c.text
                for c in golden
                if c.procedure == row.procedure_id
                and c.satisfied
                and dict(c.params) == instance.params
            )
            wrong = check(row.procedure_id, "A plain little text.", lang="en", **instance.params)
            if not wrong.satisfied:
                out.append((row, instance, text))
    assert len(out) >= 6, "need several instances the wrong answer fails"
    return out


def _repairs_then(golden: str, *, after: int) -> Callable[[str], str]:
    """Wrong on the first prompt and the first `after - 1` repairs, golden from repair `after`."""
    seen = 0

    def respond(prompt: str) -> str:
        nonlocal seen
        if not is_feedback(prompt):
            seen = 0
            return WRONG
        seen += 1
        return _fenced(golden) if seen >= after else WRONG

    return respond


class Recording:
    """A FakeModel wrapper that records the history each call was given."""

    id = "recording"
    backend = FAKE_BACKEND

    def __init__(self, respond: Callable[[str], str]) -> None:
        self.fake = FakeModel(respond)
        self.histories: list[list[str]] = []

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
        return self.fake.complete(prompt, params=params)

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        self.histories.append([t.prompt for t in history])
        return self.fake.converse(history, prompt, params=params)


# --- one chain ------------------------------------------------------------------------------


def test_a_model_that_fails_once_is_repaired_and_the_chain_stops(
    cases: list[tuple[Row, Instance, str]],
) -> None:
    row, instance, golden = cases[0]
    model = Recording(_repairs_then(golden, after=1))
    record = run_instance(instance, row, model, PARAMS, repair_rounds=3)
    assert record.report is not None and not record.report.satisfied
    (repair,) = record.repairs  # three rounds allowed, one used: satisfaction ends the chain
    assert repair.report is not None and repair.report.satisfied
    assert repair.prompt == render_feedback(record.report, "en")
    assert len(model.histories) == 2


def test_a_model_that_never_improves_spends_every_round(
    cases: list[tuple[Row, Instance, str]],
) -> None:
    row, instance, _ = cases[0]
    model = Recording(lambda p: WRONG)
    record = run_instance(instance, row, model, PARAMS, repair_rounds=3)
    assert len(record.repairs) == 3
    previous = record.report
    for attempt in record.repairs:
        assert previous is not None
        assert attempt.prompt == render_feedback(previous, "en")  # from the last report alone
        assert attempt.report is not None and not attempt.report.satisfied
        previous = attempt.report


def test_each_repair_continues_the_same_conversation(
    cases: list[tuple[Row, Instance, str]],
) -> None:
    row, instance, _ = cases[0]
    model = Recording(lambda p: WRONG)
    record = run_instance(instance, row, model, PARAMS, repair_rounds=2)
    prompts = [record.prompt, *(a.prompt for a in record.repairs)]
    assert model.histories == [prompts[:k] for k in range(3)]


def test_a_model_error_in_a_repair_is_recorded_and_ends_the_chain(
    cases: list[tuple[Row, Instance, str]],
) -> None:
    row, instance, _ = cases[0]

    def respond(prompt: str) -> str:
        if not is_feedback(prompt):
            return WRONG
        raise ModelCallError("down")

    record = run_instance(instance, row, FakeModel(respond), PARAMS, repair_rounds=3)
    (attempt,) = record.repairs
    assert attempt.report is None and attempt.error == "ModelCallError: down"
    assert attempt.extraction is None and attempt.completion is None


class Refusing:
    """Answers the first prompt with `first`, every repair with a refusal."""

    id = "refusing"
    backend = FAKE_BACKEND

    def __init__(self, first: str) -> None:
        self.first, self.calls = first, 0

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
        raise NotImplementedError

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        self.calls += 1
        refused = self.calls > 1
        completion = Completion(
            text="" if refused else self.first,
            stop_reason="refusal" if refused else "end_turn",
            refusal_category=None,
            input_tokens=0,
            output_tokens=0,
            latency_s=0.0,
            model="m",
        )
        return Turn(prompt=prompt, completion=completion)


def test_a_refused_repair_ends_the_chain(cases: list[tuple[Row, Instance, str]]) -> None:
    row, instance, _ = cases[0]
    model = Refusing(WRONG)
    record = run_instance(instance, row, model, PARAMS, repair_rounds=3)
    (attempt,) = record.repairs
    assert attempt.report is None and attempt.extraction is not None
    assert attempt.extraction.status == "refused"
    assert model.calls == 2


@pytest.mark.parametrize(
    ("bad", "status"), [(LOST_FENCE, "ambiguous"), ("   ", "empty")], ids=["ambiguous", "empty"]
)
@pytest.mark.parametrize("stage", ["first", "repair"])
def test_an_empty_or_ambiguous_answer_gets_a_format_repair(
    cases: list[tuple[Row, Instance, str]], bad: str, status: ExtractionStatus, stage: str
) -> None:
    """R41: at round 0 or in a repair round, the format message is sent and the chain goes on."""
    row, instance, golden = cases[0]
    model = Recording(
        lambda p: (
            _fenced(golden)
            if is_feedback(p) and p == render_format_feedback(status, "en")
            else (bad if stage == "first" or is_feedback(p) else WRONG)
        )
    )
    record = run_instance(instance, row, model, PARAMS, repair_rounds=3)
    if stage == "first":
        assert record.report is None and record.extraction is not None
        assert record.extraction.status == status
        (attempt,) = record.repairs
        assert attempt.prompt == render_format_feedback(status, "en")
    else:
        first, second = record.repairs  # score feedback, then the format message
        assert first.extraction is not None and first.extraction.status == status
        assert second.prompt == render_format_feedback(status, "en")
        attempt = second
    assert attempt.report is not None and attempt.report.satisfied


def test_a_format_repair_that_stays_malformed_spends_every_round(
    cases: list[tuple[Row, Instance, str]],
) -> None:
    row, instance, _ = cases[0]
    record = run_instance(instance, row, FakeModel(lambda p: LOST_FENCE), PARAMS, repair_rounds=2)
    assert [a.prompt for a in record.repairs] == [render_format_feedback("ambiguous", "en")] * 2
    assert all(a.report is None for a in record.repairs)


def test_a_format_repair_that_then_scores_continues_as_a_score_repair_chain(
    cases: list[tuple[Row, Instance, str]],
) -> None:
    """Malformed, format message, scored but wrong, score feedback, golden: within K = 3."""
    row, instance, golden = cases[0]
    answers = iter([LOST_FENCE, WRONG, _fenced(golden)])
    model = Recording(lambda p: next(answers))
    record = run_instance(instance, row, model, PARAMS, repair_rounds=3)
    format_prompt, score_prompt = record.repairs[0].prompt, record.repairs[1].prompt
    assert format_prompt == render_format_feedback("ambiguous", "en")
    assert record.repairs[0].report is not None and not record.repairs[0].report.satisfied
    assert score_prompt == render_feedback(record.repairs[0].report, "en")
    assert len(record.repairs) == 2 <= 3
    assert record.repairs[1].report is not None and record.repairs[1].report.satisfied
    assert model.histories[-1] == [record.prompt, format_prompt]


class Truncating:
    """Answers every prompt with an unclosed fence that stopped at `max_tokens`."""

    id = "truncating"
    backend = FAKE_BACKEND

    def __init__(self) -> None:
        self.calls = 0

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
        raise NotImplementedError

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        self.calls += 1
        completion = Completion(
            text="```\nunfinished",
            stop_reason="max_tokens",
            refusal_category=None,
            input_tokens=0,
            output_tokens=0,
            latency_s=0.0,
            model="m",
        )
        return Turn(prompt=prompt, completion=completion)


def test_an_answer_cut_off_at_max_tokens_is_not_format_repaired(
    cases: list[tuple[Row, Instance, str]],
) -> None:
    """R44: an unclosed fence from a truncation is not a format fault; the chain ends."""
    row, instance, _ = cases[0]
    model = Truncating()
    record = run_instance(instance, row, model, PARAMS, repair_rounds=3)
    assert record.extraction is not None and record.extraction.status == "ambiguous"
    assert record.repairs == [] and model.calls == 1


def test_a_satisfied_first_answer_is_not_repaired(cases: list[tuple[Row, Instance, str]]) -> None:
    row, instance, golden = cases[0]

    def respond(prompt: str) -> str:
        if is_feedback(prompt):
            pytest.fail("a repair was requested")
        return _fenced(golden)

    record = run_instance(instance, row, FakeModel(respond), PARAMS, repair_rounds=3)
    assert record.repairs == []


def test_a_first_answer_that_raised_is_not_repaired(
    cases: list[tuple[Row, Instance, str]],
) -> None:
    row, instance, _ = cases[0]

    def respond(prompt: str) -> str:
        raise ModelCallError("down")

    record = run_instance(instance, row, FakeModel(respond), PARAMS, repair_rounds=3)
    assert record.repairs == [] and record.error is not None


def test_zero_rounds_is_single_turn(cases: list[tuple[Row, Instance, str]]) -> None:
    row, instance, _ = cases[0]
    model = Recording(lambda p: WRONG)
    record = run_instance(instance, row, model, PARAMS)
    assert record.repairs == [] and model.histories == [[]]
    assert record.report is not None and not record.report.satisfied


# --- a whole run with K = 2 -----------------------------------------------------------------


def _scripted_run(
    cases: list[tuple[Row, Instance, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rounds: int,
) -> tuple[RunResult, Path]:
    """Six instances: right first time, repaired after 1, after 2, after 3, never, lost fence."""
    chosen = cases[:6]
    behaviours: list[Callable[[str], str]] = [
        lambda p: _fenced(chosen[0][2]),
        _repairs_then(chosen[1][2], after=1),
        _repairs_then(chosen[2][2], after=2),
        _repairs_then(chosen[3][2], after=3),
        lambda p: WRONG,
        lambda p: LOST_FENCE if is_feedback(p) else WRONG,
    ]
    by_prompt = {render_prompt(i): b for (_, i, _), b in zip(chosen, behaviours, strict=True)}
    current: list[Callable[[str], str]] = []

    def respond(prompt: str) -> str:
        if not is_feedback(prompt):
            current[:] = [by_prompt[prompt]]
        return current[0](prompt)

    rows = list({r.procedure_id: r for r, _, _ in chosen}.values())
    plan = [i for _, i, _ in chosen]
    journal = tmp_path / "run.json.jsonl"
    monkeypatch.setattr(run_module, "plan_instances", lambda *a, **k: plan)
    result = run(
        rows, FakeModel(respond), PARAMS, lang="en", seed=0, n=1, origin="fixture",
        limit=None, excluded=[], journal=journal, repair_rounds=rounds,
    )  # fmt: skip
    return result, journal


def test_a_k2_run_measures_repair_at_k(
    cases: list[tuple[Row, Instance, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, journal = _scripted_run(cases, tmp_path, monkeypatch, rounds=2)
    agg = result.aggregates
    assert [len(r.repairs) for r in result.records] == [0, 1, 2, 2, 2, 2]
    assert agg.scored == 6
    assert agg.repair_at_k == [1 / 6, 2 / 6, 3 / 6]
    assert agg.repair_at_k[0] == agg.pass_at_1
    assert agg.repair_at_k_strict == [1 / 6, 2 / 6, 3 / 6]
    assert agg.repairs == 9 and agg.repair_unscored == 2
    m = result.manifest
    assert (m.repair_rounds, m.feedback_template_version) == (2, FEEDBACK_TEMPLATE_VERSION)
    # The journal holds each record once, with its whole chain.
    first, *lines = journal.read_text(encoding="utf-8").splitlines()
    assert Manifest.model_validate_json(first).repair_rounds == 2
    assert [InstanceRecord.model_validate_json(line) for line in lines] == result.records


def test_zero_rounds_records_no_feedback_version(
    cases: list[tuple[Row, Instance, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _scripted_run(cases, tmp_path, monkeypatch, rounds=0)
    assert all(r.repairs == [] for r in result.records)
    assert result.manifest.repair_rounds == 0
    assert result.manifest.feedback_template_version is None
    assert result.aggregates.repair_at_k == [result.aggregates.pass_at_1]
    assert result.aggregates.repairs == 0


def test_negative_rounds_are_rejected() -> None:
    rows, _ = mintable_pool("en")
    with pytest.raises(ValueError, match="repair_rounds"):
        run(
            rows, FakeModel(lambda p: WRONG), PARAMS, lang="en", seed=0, n=1, origin="minted",
            limit=1, excluded=[], repair_rounds=-1,
        )  # fmt: skip


def test_a_language_without_feedback_fails_before_any_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows, _ = mintable_pool("en")
    monkeypatch.setattr(run_module, "FEEDBACK_LANGS", ())

    def never(prompt: str) -> str:
        pytest.fail("a model call was made")

    with pytest.raises(ValueError, match="feedback"):
        run(
            rows, FakeModel(never), PARAMS, lang="en", seed=0, n=1, origin="minted",
            limit=1, excluded=[], repair_rounds=1,
        )  # fmt: skip


# --- the aggregate on hand-built records ----------------------------------------------------


def _report(satisfied: bool) -> Report:
    return Report(
        procedure="p",
        satisfied=satisfied,
        score=1.0 if satisfied else 0.5,
        violations=[] if satisfied else [Violation(rule="r", found="f", expected="e")],
    )


def _completion(tokens: int) -> Completion:
    return Completion(
        text="",
        stop_reason="end_turn",
        refusal_category=None,
        input_tokens=tokens,
        output_tokens=tokens,
        latency_s=0.0,
        model="m",
    )


def _attempt(outcome: bool | None, tokens: int = 1) -> RepairAttempt:
    """`True`/`False`: scored and (un)satisfied; `None`: unscored."""
    return RepairAttempt(
        prompt="feedback",
        completion=_completion(tokens),
        error=None,
        extraction=Extraction(status="ambiguous" if outcome is None else "fenced", text=None),
        report=None if outcome is None else _report(outcome),
    )


def _record(first: bool | None, repairs: list[bool | None]) -> InstanceRecord:
    """A round-0 outcome and a chain as `run_instance` builds one."""
    return InstanceRecord(
        instance=Instance(procedure_id="p", lang="en", params={}, seed=1, origin="minted"),
        row_external_proof=False,
        family="f",
        prompt="p",
        completion=_completion(10),
        error=None,
        extraction=Extraction(status="ambiguous" if first is None else "fenced", text=None),
        report=None if first is None else _report(first),
        repairs=[_attempt(o) for o in repairs],
    )


def _chain(rng: random.Random, rounds: int) -> InstanceRecord:
    first = rng.choice([True, False, None])
    repairs: list[bool | None] = []
    if first is not True:
        while len(repairs) < rounds:
            outcome = rng.choice([True, False, None])
            repairs.append(outcome)
            if outcome is not False:
                break
    return _record(first, repairs)


@pytest.mark.parametrize("seed", range(40))
def test_repair_at_k_starts_at_pass_at_1_and_never_decreases(seed: int) -> None:
    rng = random.Random(seed)
    rounds = rng.randint(0, 4)
    records = [_chain(rng, rounds) for _ in range(rng.randint(1, 12))]
    agg = Aggregates.from_records(records, repair_rounds=rounds)
    if agg.pass_at_1 is None:
        assert agg.repair_at_k == []
        return
    assert len(agg.repair_at_k) == rounds + 1
    assert agg.repair_at_k[0] == agg.pass_at_1
    assert all(a <= b for a, b in zip(agg.repair_at_k, agg.repair_at_k[1:], strict=False))
    assert all(0.0 <= v <= 1.0 for v in agg.repair_at_k)


@pytest.mark.parametrize("seed", range(40))
def test_repair_at_k_strict_starts_at_pass_at_1_strict_and_never_decreases(seed: int) -> None:
    rng = random.Random(seed)
    rounds = rng.randint(0, 4)
    records = [_chain(rng, rounds) for _ in range(rng.randint(1, 12))]
    agg = Aggregates.from_records(records, repair_rounds=rounds)
    assert len(agg.repair_at_k_strict) == rounds + 1
    assert agg.repair_at_k_strict[0] == agg.pass_at_1_strict
    assert all(
        a <= b for a, b in zip(agg.repair_at_k_strict, agg.repair_at_k_strict[1:], strict=False)
    )
    assert all(0.0 <= v <= 1.0 for v in agg.repair_at_k_strict)


def test_repair_arithmetic() -> None:
    records = [
        _record(True, []),
        _record(False, [True]),
        _record(False, [False, True]),
        _record(False, [None]),
        _record(False, [False, False]),
        _record(None, []),  # unscored at round 0: outside the denominator
    ]
    agg = Aggregates.from_records(records, repair_rounds=2)
    assert agg.repair_at_k == [1 / 5, 2 / 5, 3 / 5]
    assert (agg.repairs, agg.repair_unscored) == (6, 1)
    assert (agg.repair_tokens_in, agg.repair_tokens_out) == (6, 6)
    assert (agg.tokens_in, agg.tokens_out) == (60, 60), "round-0 tokens exclude repairs"


def test_a_k2_result_without_the_strict_curve_recomputes_it_from_its_records(
    cases: list[tuple[Row, Instance, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Written between R33 and R42: a K = 2 run must not load with a K = 0 strict list."""
    result, _ = _scripted_run(cases, tmp_path, monkeypatch, rounds=2)
    raw = json.loads(result.model_dump_json())
    del raw["aggregates"]["repair_at_k_strict"]
    del raw["aggregates"]["repair_truncated"]
    del raw["manifest"]["bench_source"]
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(raw), encoding="utf-8")
    loaded = RunResult.load(legacy)
    assert loaded.aggregates.repair_at_k_strict == result.aggregates.repair_at_k_strict
    assert len(loaded.aggregates.repair_at_k_strict) == 3
    assert loaded.aggregates.repair_at_k_strict != [loaded.aggregates.pass_at_1_strict]


def test_strict_repair_counts_an_unscored_first_answer_repaired_by_a_format_message() -> None:
    records = [
        _record(True, []),
        _record(None, [True]),  # unscored at round 0, satisfied after the format repair
        _record(None, [None, False]),
        _record(False, [True]),
    ]
    agg = Aggregates.from_records(records, repair_rounds=2)
    assert agg.repair_at_k == [1 / 2, 1.0, 1.0]  # scored at round 0: records 0 and 3 only
    assert agg.repair_at_k_strict == [1 / 4, 3 / 4, 3 / 4]
    assert agg.pass_at_1_strict == 1 / 4


def test_nothing_scored_leaves_strict_defined_over_all_instances() -> None:
    agg = Aggregates.from_records([_record(None, [True])], repair_rounds=1)
    assert agg.repair_at_k == [] and agg.repair_at_k_strict == [0.0, 1.0]
    assert Aggregates.from_records([], repair_rounds=1).repair_at_k_strict == []


def test_truncated_repairs_are_counted() -> None:
    def truncated(attempt: RepairAttempt) -> RepairAttempt:
        assert attempt.completion is not None
        return attempt.model_copy(
            update={
                "completion": attempt.completion.model_copy(update={"stop_reason": "max_tokens"})
            }
        )

    record = _record(False, [False, True])
    record = record.model_copy(
        update={"repairs": [truncated(record.repairs[0]), record.repairs[1]]}
    )
    agg = Aggregates.from_records([record], repair_rounds=2)
    assert (agg.repairs, agg.repair_truncated, agg.truncated) == (2, 1, 0)


def test_records_with_more_repairs_than_the_run_allowed_are_rejected() -> None:
    with pytest.raises(ValueError, match="more than"):
        Aggregates.from_records([_record(False, [False, False])], repair_rounds=1)


def test_nothing_scored_at_round_0_leaves_repair_at_k_empty() -> None:
    assert Aggregates.from_records([_record(None, [])], repair_rounds=2).repair_at_k == []
