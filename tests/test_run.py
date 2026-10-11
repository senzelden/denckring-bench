"""The run loop (Phase 1): plan, render, complete, extract, check — FakeModel only, no network."""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic
import httpx2 as httpx
import pytest
from denckring import check

from denckring_bench import run as run_module
from denckring_bench.manifest import Manifest
from denckring_bench.mint import from_fixture, mint, mintable_pool
from denckring_bench.models import (
    FAKE_BACKEND,
    Completion,
    FakeModel,
    ModelCallError,
    SamplingParams,
    Turn,
)
from denckring_bench.prompts import render_prompt
from denckring_bench.run import InstanceRecord, plan_instances, run, run_instance
from denckring_bench.tiers import Row, met_cases

PARAMS = SamplingParams(max_tokens=64)


@pytest.fixture(scope="module")
def rows() -> list[Row]:
    rows, _ = mintable_pool("en")
    return rows


@pytest.fixture(scope="module")
def fixture_rows(rows: list[Row]) -> list[Row]:
    """Rows with at least one fixture instance (`from_fixture` skips unrenderable cases)."""
    return [row for row in rows if from_fixture(row.procedure_id, "en")]


def _golden_by_prompt(rows: list[Row]) -> dict[str, str]:
    """Each fixture instance's prompt, mapped to its satisfied golden text."""
    cases = met_cases("en")
    out: dict[str, str] = {}
    for row in rows:
        own = iter(c for c in cases if c.procedure == row.procedure_id and c.satisfied)
        for instance in from_fixture(row.procedure_id, "en"):
            case = next(c for c in own if dict(c.params) == instance.params)
            out[render_prompt(instance)] = case.text
    return out


def _fenced(text: str) -> str:
    return f"Here you go:\n\n```\n{text}\n```\n"


class Scripted:
    """A model whose i-th call behaves as `script[i % len(script)]` says."""

    id = "scripted"
    backend = FAKE_BACKEND

    def __init__(self, script: list[Callable[[str], Completion]]) -> None:
        self.script = script
        self.calls = 0

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
        action = self.script[self.calls % len(self.script)]
        self.calls += 1
        return action(prompt)

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        return Turn(prompt=prompt, completion=self.complete(prompt, params=params))


def _completion(text: str, stop_reason: str = "end_turn") -> Completion:
    return Completion(
        text=text,
        stop_reason=stop_reason,
        refusal_category=None,
        input_tokens=10,
        output_tokens=5,
        latency_s=0.5,
        model="scripted",
    )


# --- planning -------------------------------------------------------------------------------


def test_minted_plan_is_rows_in_pool_order_then_index(rows: list[Row]) -> None:
    few = rows[:3]
    plan = plan_instances(few, lang="en", seed=1, n=2, origin="minted")
    assert [i.procedure_id for i in plan] == [r.procedure_id for r in few for _ in range(2)]
    assert all(i.origin == "minted" for i in plan)
    # Each instance is exactly what `mint` gives for its recorded seed.
    assert plan == [mint(i.procedure_id, "en", i.seed) for i in plan if i.seed is not None]


def test_same_seed_same_plan(rows: list[Row]) -> None:
    assert plan_instances(rows[:4], lang="en", seed=5, n=3, origin="minted") == plan_instances(
        rows[:4], lang="en", seed=5, n=3, origin="minted"
    )


def test_different_run_seeds_give_different_instance_seeds(rows: list[Row]) -> None:
    seeds: dict[int, set[int | None]] = {
        run_seed: {
            i.seed for i in plan_instances(rows[:1], lang="en", seed=run_seed, n=5, origin="minted")
        }
        for run_seed in (0, 1, 2)
    }
    assert all(len(s) == 5 for s in seeds.values()), "indices within a run must not collide"
    assert seeds[0].isdisjoint(seeds[1])
    assert seeds[0].isdisjoint(seeds[2])
    assert seeds[1].isdisjoint(seeds[2])


def test_fixture_plan_is_every_fixture_instance_and_ignores_n(rows: list[Row]) -> None:
    few = rows[:5]
    expected = [i for r in few for i in from_fixture(r.procedure_id, "en")]
    assert plan_instances(few, lang="en", seed=0, n=1, origin="fixture") == expected
    assert plan_instances(few, lang="en", seed=0, n=9, origin="fixture") == expected


# --- one instance ---------------------------------------------------------------------------


def test_run_instance_records_row_proof_and_family(fixture_rows: list[Row]) -> None:
    for row in (
        next(r for r in fixture_rows if r.external_proof),
        next(r for r in fixture_rows if not r.external_proof),
    ):
        instance = from_fixture(row.procedure_id, "en")[0]
        record = run_instance(instance, row, FakeModel(lambda p: "x"), PARAMS)
        assert (record.row_external_proof, record.family) == (row.external_proof, row.family)
        assert record.prompt == render_prompt(instance)


def test_model_exception_is_recorded_not_raised(fixture_rows: list[Row]) -> None:
    row = fixture_rows[0]
    instance = from_fixture(row.procedure_id, "en")[0]

    def boom(prompt: str) -> str:
        raise ModelCallError("network down")

    record = run_instance(instance, row, FakeModel(boom), PARAMS)
    assert record.error == "ModelCallError: network down"
    assert (record.completion, record.extraction, record.report) == (None, None, None)


def test_an_sdk_api_error_is_recorded_per_instance(rows: list[Row]) -> None:
    """Ruling R54: the `anthropic` SDK's API errors are this instance's, not the run's."""
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")

    def down(prompt: str) -> Completion:
        raise anthropic.APIConnectionError(request=request)

    model = Scripted([lambda p: _completion("x"), down])
    result = run(
        rows, model, PARAMS, lang="en", seed=0, n=1, origin="minted", limit=4, excluded=[]
    )  # fmt: skip
    assert model.calls == 4
    assert [r.error for r in result.records] == [
        None, "APIConnectionError: Connection error.", None, "APIConnectionError: Connection error."
    ]  # fmt: skip
    assert result.aggregates.error == 2


@pytest.mark.parametrize("error", [ValueError, TypeError, KeyError])
def test_a_model_bug_ends_the_run_and_keeps_the_journal(
    rows: list[Row], tmp_path: Path, error: type[Exception]
) -> None:
    """Ruling R54: a model call that raises anything but an API error is a bug, not a record.

    A `ValueError` like the SDK's client-side refusal of a long non-streaming request would
    otherwise be recorded once per instance and published as a run of errors.
    """

    def bug(prompt: str) -> Completion:
        raise error("Streaming is required")

    model = Scripted([lambda p: _completion("x"), lambda p: _completion("x"), bug])
    journal = tmp_path / "run.json.jsonl"
    with pytest.raises(error, match="Streaming is required"):
        run(
            rows, model, PARAMS, lang="en", seed=0, n=1, origin="minted", limit=5,
            excluded=[], journal=journal,
        )  # fmt: skip
    assert model.calls == 3
    _, records = _journal_lines(journal)
    assert len(records) == 2 and all(r.error is None for r in records)


def test_rows_without_a_renderable_fixture_add_nothing_to_a_fixture_plan(
    rows: list[Row], fixture_rows: list[Row]
) -> None:
    without = [row for row in rows if row not in fixture_rows]
    assert without, "expected snowball and friends to have no renderable fixture case"
    assert plan_instances(without, lang="en", seed=0, n=1, origin="fixture") == []


def test_render_exceptions_are_not_caught(fixture_rows: list[Row]) -> None:
    row = fixture_rows[0]
    bad = from_fixture(row.procedure_id, "en")[0].model_copy(update={"lang": "xx"})
    with pytest.raises(ValueError, match="no prompt wrapper"):
        run_instance(bad, row, FakeModel(lambda p: "```\nx\n```"), PARAMS)


def test_check_exceptions_are_not_caught(
    fixture_rows: list[Row], monkeypatch: pytest.MonkeyPatch
) -> None:
    row = fixture_rows[0]
    instance = from_fixture(row.procedure_id, "en")[0]

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("checker bug")

    monkeypatch.setattr(run_module, "check", broken)
    with pytest.raises(RuntimeError, match="checker bug"):
        run_instance(instance, row, FakeModel(lambda p: "```\nx\n```"), PARAMS)


@pytest.mark.parametrize(
    ("text", "stop_reason", "status", "checked"),
    [
        ("```\nsome text\n```", "end_turn", "fenced", True),
        ("some text, no fence", "end_turn", "bare", True),
        ("  \n\n", "end_turn", "empty", False),
        ("```\na\n```\n```\nb\n```", "end_turn", "ambiguous", False),
        ("I can't help with that.", "refusal", "refused", False),
    ],
)
def test_only_fenced_and_bare_are_checked(
    fixture_rows: list[Row], text: str, stop_reason: str, status: str, checked: bool
) -> None:
    row = fixture_rows[0]
    instance = from_fixture(row.procedure_id, "en")[0]
    model = Scripted([lambda p: _completion(text, stop_reason)])
    record = run_instance(instance, row, model, PARAMS)
    assert record.extraction is not None and record.extraction.status == status
    assert (record.report is not None) == checked
    assert record.error is None


# --- whole runs -----------------------------------------------------------------------------

FIXED = datetime(2026, 9, 29, 12, 34, 56, tzinfo=UTC)


def test_golden_texts_in_fences_score_everything(fixture_rows: list[Row]) -> None:
    rows = fixture_rows
    golden = _golden_by_prompt(rows)
    model = FakeModel(lambda p: _fenced(golden[p]))
    result = run(
        rows, model, PARAMS, lang="en", seed=0, n=1, origin="fixture", limit=None, excluded=[]
    )
    assert len(result.records) == sum(len(from_fixture(r.procedure_id, "en")) for r in rows)
    assert all(r.extraction is not None and r.extraction.status == "fenced" for r in result.records)
    assert all(r.report is not None and r.report.satisfied for r in result.records)
    agg = result.aggregates
    assert agg.scored == agg.instances == len(result.records)
    assert agg.pass_at_1 == agg.pass_at_1_strict == agg.score_at_1 == 1.0
    assert agg.extraction_failure_rate == 0.0
    assert agg.violation_rules == {}


def test_mixed_outcomes_land_in_their_buckets_and_the_run_continues(
    fixture_rows: list[Row],
) -> None:
    rows = fixture_rows[:12]  # each has at least one instance; the run is limited to 12
    golden = _golden_by_prompt(rows)

    def raises(prompt: str) -> Completion:
        raise ModelCallError("slow")

    script: list[Callable[[str], Completion]] = [
        lambda p: _completion(_fenced(golden[p])),  # fenced, satisfied
        lambda p: _completion("Sure! Here is a poem about nothing much."),  # bare, checked
        lambda p: _completion("```\na\n```\n```\nb\n```"),  # ambiguous
        raises,  # error
        lambda p: _completion("no", stop_reason="refusal"),  # refused
        lambda p: _completion(""),  # empty
    ]
    model = Scripted(script)
    result = run(
        rows, model, PARAMS, lang="en", seed=0, n=1, origin="fixture", limit=12, excluded=[]
    )
    records = result.records
    assert len(records) == 12 and model.calls == 12, "an error must not stop the run"

    statuses = [r.extraction.status if r.extraction else "error" for r in records]
    assert statuses == ["fenced", "bare", "ambiguous", "error", "refused", "empty"] * 2
    assert [r.error for r in records if r.error] == ["ModelCallError: slow"] * 2

    agg = result.aggregates
    assert agg.instances == 12
    assert agg.scored == 4
    assert agg.extraction == {"fenced": 2, "bare": 2, "empty": 2, "ambiguous": 2, "refused": 2}
    assert agg.error == 2
    assert agg.extraction_failure_rate == 8 / 12

    reports = [r.report for r in records if r.report is not None]
    satisfied = sum(r.satisfied for r in reports)
    assert satisfied >= 2  # the two golden texts
    assert agg.pass_at_1 == satisfied / 4
    assert agg.pass_at_1_strict == satisfied / 12
    assert agg.pass_at_1 != agg.pass_at_1_strict
    assert agg.score_at_1 == sum(r.score for r in reports) / 4


def test_limit_truncates_the_plan(rows: list[Row]) -> None:
    model = FakeModel(lambda p: "x")
    plan = plan_instances(rows, lang="en", seed=3, n=2, origin="minted")
    result = run(rows, model, PARAMS, lang="en", seed=3, n=2, origin="minted", limit=5, excluded=[])
    assert [r.instance for r in result.records] == plan[:5]
    assert result.manifest.limit == 5


def test_run_records_manifest_and_exclusions(rows: list[Row]) -> None:
    _, excluded = mintable_pool("en")
    result = run(
        rows[:2],
        FakeModel(lambda p: "x", id="fake-1"),
        PARAMS,
        lang="en",
        seed=9,
        n=1,
        origin="minted",
        limit=None,
        excluded=excluded,
        clock=lambda: FIXED,
    )
    assert result.excluded == excluded
    m = result.manifest
    assert (m.model_id, m.sampling, m.seed, m.n, m.lang, m.origin) == (
        "fake-1",
        PARAMS,
        9,
        1,
        "en",
        "minted",
    )
    assert m.started_at == "2026-09-29T12:34:56+00:00"
    assert all(isinstance(r, InstanceRecord) for r in result.records)


def test_all_errors_run_still_carries_run_provenance(rows: list[Row]) -> None:
    def boom(prompt: str) -> str:
        raise ModelCallError("down")

    kwargs = {"lang": "en", "seed": 2, "n": 1, "origin": "minted", "excluded": []}
    failed = run(rows, FakeModel(boom), PARAMS, limit=3, **kwargs)  # type: ignore[arg-type]
    assert failed.aggregates.scored == 0
    scored = run(rows, FakeModel(lambda p: "x"), PARAMS, limit=3, **kwargs)  # type: ignore[arg-type]
    assert scored.aggregates.scored == 3
    assert failed.manifest.denckring_provenance is not None
    assert failed.manifest.denckring_provenance == scored.manifest.denckring_provenance


def test_empty_plan_is_rejected() -> None:
    with pytest.raises(ValueError, match="plan is empty"):
        run(
            [], FakeModel(lambda p: "x"), PARAMS, lang="en", seed=0, n=1,
            origin="minted", limit=None, excluded=[],
        )  # fmt: skip


@pytest.mark.parametrize("limit", [0, -1])
def test_limit_below_one_is_rejected(rows: list[Row], limit: int) -> None:
    model = FakeModel(lambda p: "x")
    with pytest.raises(ValueError, match="limit"):
        run(rows, model, PARAMS, lang="en", seed=0, n=1, origin="minted", limit=limit, excluded=[])


def test_an_empty_check_yields_run_provenance_for_every_row(rows: list[Row]) -> None:
    for row in rows:
        instance = mint(row.procedure_id, "en", 1)
        report = check(row.procedure_id, "", lang="en", **instance.params)
        assert report.provenance is not None, row.procedure_id


def test_provenance_fallback_is_computed_before_any_model_call(
    rows: list[Row], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no provenance")

    monkeypatch.setattr(run_module, "check", broken)
    model = Scripted([lambda p: _completion("x")])
    with pytest.raises(RuntimeError, match="no provenance"):
        run(rows, model, PARAMS, lang="en", seed=0, n=1, origin="minted", limit=2, excluded=[])
    assert model.calls == 0


# --- the journal: records persisted as they land (a crash must not lose paid completions) ---


def _journal_lines(path: Path) -> tuple[Manifest, list[InstanceRecord]]:
    first, *rest = path.read_text(encoding="utf-8").splitlines()
    return Manifest.model_validate_json(first), [
        InstanceRecord.model_validate_json(line) for line in rest
    ]


def test_journal_holds_the_manifest_then_every_record(rows: list[Row], tmp_path: Path) -> None:
    journal = tmp_path / "run.json.jsonl"
    result = run(
        rows, FakeModel(lambda p: "x"), PARAMS, lang="en", seed=4, n=1, origin="minted",
        limit=3, excluded=[], journal=journal,
    )  # fmt: skip
    manifest, records = _journal_lines(journal)
    assert records == result.records
    assert (manifest.seed, manifest.model_id, manifest.limit) == (4, "fake", 3)


def test_run_never_overwrites_an_existing_journal(rows: list[Row], tmp_path: Path) -> None:
    journal = tmp_path / "run.json.jsonl"
    journal.write_text("paid completions\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run(
            rows, FakeModel(lambda p: "x"), PARAMS, lang="en", seed=4, n=1, origin="minted",
            limit=1, excluded=[], journal=journal,
        )  # fmt: skip
    assert journal.read_text(encoding="utf-8") == "paid completions\n"


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_a_crash_on_instance_3_leaves_the_first_2_records_and_propagates(
    rows: list[Row], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    real_check = check

    def crashing_check(procedure_id: str, text: str, **kwargs: Any) -> Any:
        if text == "BOOM":  # an unguarded checker bug (ruling R22)
            raise RuntimeError("checker bug")
        return real_check(procedure_id, text, **kwargs)

    def third(prompt: str) -> Completion:
        if error is KeyboardInterrupt:
            raise KeyboardInterrupt
        return _completion("BOOM")

    monkeypatch.setattr(run_module, "check", crashing_check)
    model = Scripted([lambda p: _completion("x"), lambda p: _completion("x"), third])
    journal = tmp_path / "run.json.jsonl"
    with pytest.raises(error):
        run(
            rows, model, PARAMS, lang="en", seed=0, n=1, origin="minted", limit=5,
            excluded=[], journal=journal,
        )  # fmt: skip
    manifest, records = _journal_lines(journal)
    assert manifest.seed == 0
    assert len(records) == 2
    assert [r.instance for r in records] == plan_instances(
        rows, lang="en", seed=0, n=1, origin="minted"
    )[:2]


def test_the_recorded_call_seed_rule_names_the_int32_reduction_on_gemini_and_mistral() -> None:
    # Final review: only the backends that send `seed % 2**31` say so; every other rule text is
    # `CALL_SEED_RULE` unchanged, and an unseeded backend records none.
    from denckring_bench.models import Backend
    from denckring_bench.run import CALL_SEED_RULE, call_seed_rule

    assert call_seed_rule(Backend(name="ollama", seeded=True)) == CALL_SEED_RULE
    for name in ("anthropic", "openai", "fake"):
        assert call_seed_rule(Backend(name=name)) is None
    for name in ("gemini", "mistral"):
        rule = call_seed_rule(Backend(name=name, seeded=True))  # type: ignore[arg-type]
        assert rule is not None and rule.startswith(CALL_SEED_RULE)
        assert rule != CALL_SEED_RULE and "% 2**31" in rule
