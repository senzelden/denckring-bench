"""Composites through the pipeline (spec D8, plan Task K2): drawing, prompts, grading, repair,
aggregates, manifest. `test_composition.py` covers the data and the witnesses (K1)."""

import json
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
import versioned_snapshot
from denckring import Report, Violation, check

from denckring_bench import composition as composition_module
from denckring_bench.composition import (
    COMPOSE_SIZES,
    MAX_COMPOSITE_ATTEMPTS,
    Composite,
    NoComposite,
    Task,
    allowed_shapes,
    compose,
    composite_floor,
    composite_witness,
    composition_version,
    eligible_rows,
    first_row,
    mint_composite,
    role,
)
from denckring_bench.fakes import PLACEHOLDER, breaking_fake, broken_witness, witness_fake
from denckring_bench.levels import LEVELS, LengthVerdict, Level, count_words
from denckring_bench.manifest import (
    Aggregates,
    InstanceRecord,
    Manifest,
    RunResult,
    _without_later_keys,
    bench_score,
    passed,
)
from denckring_bench.mint import Instance, mint, mintable_pool
from denckring_bench.models import FakeModel, SamplingParams
from denckring_bench.prompts import (
    _COMPOSITE,
    _FENCE_INSTRUCTION,
    COMPOSITE_TEMPLATE_VERSION,
    FEEDBACK_TEMPLATE_VERSION,
    MAX_FEEDBACK_VIOLATIONS,
    PROMPT_TEMPLATE_VERSION,
    is_feedback,
    render_composite_feedback,
    render_prompt,
)
from denckring_bench.run import composite_seed, instance_seed, plan_instances, run, run_composite
from denckring_bench.templates import render_hint
from denckring_bench.tiers import Row
from denckring_bench.witnesses import NoWitness

FENCE = _FENCE_INSTRUCTION["en"]
PRE_REPAIR = Path(__file__).parent / "data" / "pre-repair-result.json"


@pytest.fixture(scope="module")
def rows() -> list[Row]:
    rows, _ = mintable_pool("en")
    return rows


@pytest.fixture(scope="module")
def few(rows: list[Row]) -> list[Row]:
    """Three lexical and three frame rows, for short composite runs."""
    lexical = [r for r in rows if role(r.procedure_id) == "lexical"][:3]
    return lexical + [r for r in rows if role(r.procedure_id) == "frame"][:3]


# --- the composite instance -----------------------------------------------------------------


def _components(level: Level = "easy") -> tuple[Instance, ...]:
    return (mint("lipogram", "en", 3, level), mint("tautogram", "en", 3, level))


def test_a_composite_carries_its_components_seed_level_floor_and_attempts() -> None:
    parts = _components("hard")
    made = Composite(components=parts, lang="en", level="hard", seed=9, word_floor=300, attempts=2)
    assert (made.k, made.procedure_ids) == (2, ("lipogram", "tautogram"))
    assert made.name == "lipogram+tautogram"
    assert Composite.model_validate_json(made.model_dump_json()) == made


@pytest.mark.parametrize(
    "change",
    [
        {"components": _components()[:1]},
        {"level": "medium"},
        {"lang": "de"},
        {"word_floor": 100},
        {"attempts": 0},
        {"components": (mint("lipogram", "en", 3), mint("lipogram", "en", 4))},
    ],
)
def test_an_inconsistent_composite_is_refused(change: dict[str, object]) -> None:
    fields: dict[str, object] = {
        "components": _components(),
        "lang": "en",
        "level": "easy",
        "seed": 1,
        "word_floor": None,
        "attempts": 1,
    }
    with pytest.raises(ValueError):
        Composite.model_validate({**fields, **change})


# --- drawing (ruling R67) -------------------------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("k", [2, 3])
def test_a_minted_composite_is_an_allowed_shape_with_a_witness(k: int, level: Level) -> None:
    for seed in range(3):
        made = mint_composite(k, "en", seed, level)
        assert made.k == k and made.level == level and made.lang == "en"
        assert tuple(sorted(made.procedure_ids)) in allowed_shapes(k, level)
        assert sum(role(pid) == "frame" for pid in made.procedure_ids) <= 1
        assert 1 <= made.attempts <= MAX_COMPOSITE_ATTEMPTS
        assert made.word_floor == composite_floor(made.components)
        text = composite_witness(made.components, "en")
        for part in made.components:
            assert check(part.procedure_id, text, lang="en", **part.params).satisfied
        if made.word_floor is not None:
            assert count_words(text, "en") >= made.word_floor


@pytest.mark.parametrize("level", LEVELS)
def test_a_composite_leads_with_a_row_drawn_uniformly_from_every_eligible_row(
    level: Level,
) -> None:
    """Ruling R68: the first row is drawn uniformly among the rows of some allowed shape (the
    documented generator, `first_row`); every composite holds its first row."""
    eligible = eligible_rows(3, level)
    assert eligible == sorted({pid for shape in allowed_shapes(3, level) for pid in shape})
    seeds = range(200 * len(eligible))
    counts = Counter(first_row(3, "en", seed, level) for seed in seeds)
    assert set(counts) == set(eligible)
    expected = len(seeds) / len(eligible)
    # Binomial sd at 200 draws per row is about 14; 5 sd either side.
    assert all(abs(n - expected) < 5 * (expected**0.5) for n in counts.values()), counts
    for seed in range(20):
        assert first_row(3, "en", seed, level) in mint_composite(3, "en", seed, level).procedure_ids


def test_a_redraw_keeps_the_first_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ruling R69: a refused draw redraws the shape and the seed, not the first row."""
    seen: list[tuple[str, ...]] = []
    failing = _Failing(fail=30)

    def recording(parts: Sequence[Instance]) -> tuple[tuple[Instance, ...], str]:
        seen.append(tuple(p.procedure_id for p in parts))
        return failing(parts)

    monkeypatch.setattr(composition_module, "compose", recording)
    made = mint_composite(3, "en", 4, "easy")
    lead = first_row(3, "en", 4, "easy")
    assert made.attempts == 31 and len(seen) == 31
    assert all(lead in shape for shape in seen) and len(set(seen)) > 1


def test_a_composite_plan_leads_every_composite_with_its_drawn_first_row(rows: list[Row]) -> None:
    plan = plan_instances(rows, lang="en", seed=2, n=3, origin="minted", level="easy", compose=3)
    ids = {r.procedure_id for r in rows}
    eligible = eligible_rows(3, "easy", ids)
    for made in plan:
        assert isinstance(made, Composite)
        lead = first_row(3, "en", made.seed, "easy", rows=ids)
        assert lead in eligible and lead in made.procedure_ids


def test_minting_a_composite_is_deterministic_and_seed_dependent() -> None:
    first = [mint_composite(2, "en", seed, "medium") for seed in range(6)]
    assert first == [mint_composite(2, "en", seed, "medium") for seed in range(6)]
    assert len({c.procedure_ids for c in first}) > 1


def test_components_are_minted_from_one_draw_seed_keyed_by_their_own_rows() -> None:
    """Each component is `mint(row, lang, s, level)` for the draw's seed `s` (the frame's
    parameters perhaps conditioned): every row's generator is keyed by its own id, so sharing
    `s` does not correlate their draws."""
    made = mint_composite(2, "en", 5, "hard")
    seeds = {part.seed for part in made.components}
    assert len(seeds) == 1
    (seed,) = seeds
    assert seed is not None
    for part in made.components:
        if role(part.procedure_id) == "lexical":
            assert part == mint(part.procedure_id, "en", seed, "hard")


class _Failing:
    """Stands in for `compose`: raises `NoWitness` for the first `fail` calls."""

    def __init__(self, fail: int) -> None:
        self.fail = fail
        self.calls = 0

    def __call__(self, parts: Sequence[Instance]) -> tuple[tuple[Instance, ...], str]:
        self.calls += 1
        if self.calls <= self.fail:
            raise NoWitness("scripted")
        return tuple(parts), "text"


def test_a_draw_without_a_witness_is_redrawn_and_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(composition_module, "compose", _Failing(fail=3))
    assert mint_composite(2, "en", 1, "easy").attempts == 4


def test_exhausting_the_attempts_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    failing = _Failing(fail=MAX_COMPOSITE_ATTEMPTS)
    monkeypatch.setattr(composition_module, "compose", failing)
    with pytest.raises(NoComposite, match=str(MAX_COMPOSITE_ATTEMPTS)):
        mint_composite(2, "en", 1, "easy")
    assert failing.calls == MAX_COMPOSITE_ATTEMPTS


@pytest.mark.parametrize("k", [0, 1, 4])
def test_only_two_or_three_rows_compose(k: int) -> None:
    with pytest.raises(ValueError):
        mint_composite(k, "en", 1, "easy")


def test_a_composite_draws_only_from_the_rows_it_is_given() -> None:
    allowed = {"lipogram", "tautogram", "univocalic", "acrostic"}
    for seed in range(5):
        assert set(mint_composite(2, "en", seed, "easy", rows=allowed).procedure_ids) <= allowed
    with pytest.raises(NoComposite):
        mint_composite(2, "en", 1, "easy", rows={"lipogram"})


# --- planning -------------------------------------------------------------------------------


def test_composite_seeds_derive_from_the_run_seed_k_and_index() -> None:
    seeds = {composite_seed(seed, k, i) for seed in (1, 2) for k in (2, 3) for i in range(20)}
    assert len(seeds) == 2 * 2 * 20
    assert composite_seed(1, 2, 0) == composite_seed(1, 2, 0)
    assert composite_seed(1, 2, 0) != instance_seed(1, 0)


@pytest.mark.parametrize("k", [2, 3])
def test_a_composite_plan_draws_pool_rows_times_n_composites(rows: list[Row], k: int) -> None:
    plan = plan_instances(rows, lang="en", seed=1, n=2, origin="minted", level="easy", compose=k)
    assert len(plan) == len(rows) * 2
    assert all(isinstance(c, Composite) and c.k == k for c in plan)
    assert [c.seed for c in plan if isinstance(c, Composite)] == [
        composite_seed(1, k, i) for i in range(len(plan))
    ]


def test_compose_1_is_the_single_row_plan(rows: list[Row]) -> None:
    plain = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", level="hard")
    assert (
        plan_instances(rows, lang="en", seed=1, n=1, origin="minted", level="hard", compose=1)
        == plain
    )
    assert all(isinstance(i, Instance) for i in plain)


def test_a_fixture_plan_does_not_compose(rows: list[Row]) -> None:
    with pytest.raises(ValueError, match="fixture"):
        plan_instances(rows, lang="en", seed=1, n=1, origin="fixture", compose=2)


# --- the draw snapshot (final review I1) -----------------------------------------------------

#: Composites of every size at every level from run seed 1, the first `SNAPSHOT_ENTRIES` of each
#: plan: each composite's JSON and its prompt, as drawn at the versions the file records, with
#: the digest of each version's content in an append-only history. A change to what a seed draws
#: (the lead and shape logic, `compose`, `condition_frame`, a frame construction) fails here
#: until COMPOSITE_DRAW_VERSION is bumped, which moves `composition_version`. Regenerate after a
#: deliberate change, with the version bumped first:
#: `uv run python -c "import test_composite as t; t.write_snapshot()"` from `tests/`.
SNAPSHOT = Path(__file__).parent / "data" / "composite-snapshot.json"
SNAPSHOT_ENTRIES = 3


def _snapshot_versions() -> dict[str, str]:
    return {
        "composite_draw_version": composition_module.COMPOSITE_DRAW_VERSION,
        "composite_template_version": COMPOSITE_TEMPLATE_VERSION,
    }


def _snapshot() -> list[dict[str, object]]:
    return [
        {"composite": json.loads(c.model_dump_json()), "prompt": render_prompt(c)}
        for k in COMPOSE_SIZES
        for level in LEVELS
        for index in range(SNAPSHOT_ENTRIES)
        for c in [mint_composite(k, "en", composite_seed(1, k, index), level)]
    ]


def write_snapshot() -> None:
    versioned_snapshot.write(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_composites_and_their_prompts_match_their_snapshot() -> None:
    """What run seed 1 draws at every size and level is what the snapshot records at the current
    draw version; a changed draw without a bump fails, and so does a bump alone."""
    versioned_snapshot.check(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_the_snapshot_entries_are_the_plan_a_run_makes(rows: list[Row]) -> None:
    """The snapshot's composites are a run's: the plan over the whole pool draws them in order."""
    for k in COMPOSE_SIZES:
        plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", compose=k)
        drawn = [mint_composite(k, "en", composite_seed(1, k, i), "easy") for i in range(2)]
        assert list(plan[:2]) == drawn


def test_the_composition_version_names_the_draw_version(monkeypatch: pytest.MonkeyPatch) -> None:
    before = composition_version()
    monkeypatch.setattr(composition_module, "COMPOSITE_DRAW_VERSION", "bumped")
    assert composition_version() != before


# --- prompts and feedback (ruling R61) -------------------------------------------------------


def test_composite_wrapper_and_feedback_text_are_pinned_to_their_version() -> None:
    made = Composite(
        components=(
            Instance(procedure_id="lipogram", lang="en", params={"forbidden": "e"}, seed=1,
                     origin="minted", level="hard", word_floor=300),
            Instance(procedure_id="tautogram", lang="en", params={"initial": "s"}, seed=1,
                     origin="minted", level="hard", word_floor=300),
        ),
        lang="en", level="hard", seed=1, word_floor=300, attempts=1,
    )  # fmt: skip
    lipogram = render_hint("lipogram", "en", {"forbidden": "e"})
    tautogram = render_hint("tautogram", "en", {"initial": "s"})
    reports = [
        Report(procedure="lipogram", satisfied=True, score=1.0, violations=[]),
        Report(
            procedure="tautogram",
            satisfied=False,
            score=0.5,
            violations=[Violation(rule="initial", found="the", expected="s", offset=4)],
        ),
    ]
    length = LengthVerdict(words=150, floor=300, met=False)
    assert (
        COMPOSITE_TEMPLATE_VERSION,
        render_prompt(made),
        render_composite_feedback(reports, "en", length),
    ) == (
        "1",
        "Write one text that meets every one of the following 2 constraints at once.\n\n"
        f"1. {lipogram}\n2. {tautogram}\n\n"
        "Write at least 300 words (numerals do not count).\n\n" + FENCE,
        "A checker found that your text does not meet every constraint. Revise it.\n"
        "Score: 0.250 (1.000 means every constraint is met).\n"
        '- rule below_word_floor, found "150 words", expected "at least 300 words"\n'
        "Constraint 1: met.\n"
        "Constraint 2: not met, score 0.500.\n"
        '- rule initial, found "the", expected "s", at character 4 of your text, counting from 0\n'
        "\n" + FENCE,
    ), "composite text changed: bump COMPOSITE_TEMPLATE_VERSION and update this pin"


@pytest.mark.parametrize("level", LEVELS)
def test_a_composite_prompt_numbers_every_components_hint(level: Level) -> None:
    made = mint_composite(3, "en", 2, level)
    prompt = render_prompt(made)
    for number, part in enumerate(made.components, start=1):
        assert f"\n{number}. {render_hint(part.procedure_id, 'en', part.params)}\n" in prompt
    assert prompt.endswith(FENCE)
    assert ("Write at least" in prompt) == (made.word_floor is not None)


def test_a_composite_has_a_floor_only_when_every_component_is_open() -> None:
    open_rows = mint("lipogram", "en", 1, "hard"), mint("tautogram", "en", 1, "hard")
    shaped = mint("acrostic", "en", 1, "hard")
    assert shaped.word_floor is None and open_rows[0].word_floor == 300
    with_shaped = Composite(
        components=(shaped, open_rows[0]), lang="en", level="hard", seed=1, word_floor=None,
        attempts=1,
    )  # fmt: skip
    assert "Write at least" not in render_prompt(with_shaped)
    all_open = Composite(
        components=open_rows, lang="en", level="hard", seed=1, word_floor=300, attempts=1
    )
    assert "Write at least 300 words" in render_prompt(all_open)


def test_composite_feedback_caps_each_components_violations_and_is_feedback() -> None:
    many = [Violation(rule="letter", found="e", expected="", offset=i) for i in range(30)]
    reports = [
        Report(procedure="lipogram", satisfied=False, score=0.1, violations=many),
        Report(procedure="tautogram", satisfied=False, score=0.2, violations=many[:2]),
    ]
    text = render_composite_feedback(reports, "en", None)
    first, second = text.split("Constraint 2:")
    assert first.count("- rule letter") == MAX_FEEDBACK_VIOLATIONS
    assert f"... and {30 - MAX_FEEDBACK_VIOLATIONS} more" in first
    assert second.count("- rule letter") == 2
    assert "Score: 0.020" in text and is_feedback(text) and text.endswith(FENCE)


def test_a_composite_that_only_missed_its_floor_is_told_so() -> None:
    reports = [Report(procedure=p, satisfied=True, score=1.0, violations=[]) for p in "ab"]
    text = render_composite_feedback(reports, "en", LengthVerdict(words=99, floor=100, met=False))
    assert text.startswith("Your text meets every constraint but is too short. Revise it.\n")
    assert "Score: 0.990" in text and "Constraint 2: met." in text and is_feedback(text)


def test_an_unsatisfied_composite_never_scores_a_printed_one() -> None:
    reports = [
        Report(procedure="a", satisfied=False, score=0.99999, violations=[]),
        Report(procedure="b", satisfied=True, score=1.0, violations=[]),
    ]
    text = render_composite_feedback(reports, "en", None)
    assert "Score: 0.999" in text and "Constraint 1: not met, score 0.999." in text


# --- grading, records and aggregates through `run` ------------------------------------------

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 1, tzinfo=UTC)


def _run(
    rows: list[Row],
    fake: Callable[[Sequence[Task]], FakeModel],
    k: int,
    level: Level,
    *,
    repair_rounds: int = 0,
    journal: Path | None = None,
) -> RunResult:
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", level=level, compose=k)
    return run(
        rows, fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK, repair_rounds=repair_rounds, level=level, compose=k,
        journal=journal,
    )  # fmt: skip


@pytest.mark.parametrize("level", ["easy", "hard"])
@pytest.mark.parametrize("k", [2, 3])
def test_the_witness_fake_passes_every_composite(rows: list[Row], k: int, level: Level) -> None:
    result = _run(rows, witness_fake, k, level)
    agg = result.aggregates
    assert agg.instances == len(rows) and agg.pass_at_1 == 1.0 and agg.score_at_1 == 1.0
    assert agg.composite is not None
    assert agg.composite.component_pass_rate == 1.0
    assert agg.composite.components_scored == k * len(rows)
    assert set(agg.composite.by_k) == {str(k)} and agg.composite.by_k[str(k)].pass_at_1 == 1.0
    composites = [r.instance for r in result.records if isinstance(r.instance, Composite)]
    assert len(composites) == len(rows)
    attempts = sum(c.attempts for c in composites)
    assert (agg.composite.attempts, agg.composite.redraws) == (attempts, attempts - len(rows))
    for record in result.records:
        assert record.report is None and record.component_reports is not None
        assert len(record.component_reports) == k


@pytest.mark.parametrize("level", ["easy", "hard"])
@pytest.mark.parametrize("k", [2, 3])
def test_breaking_one_component_fails_the_composite_and_counts_the_rest(
    rows: list[Row], k: int, level: Level
) -> None:
    result = _run(rows, breaking_fake, k, level)
    agg = result.aggregates
    assert agg.composite is not None
    assert agg.scored == len(rows) and agg.pass_at_1 == 0.0
    assert agg.composite.component_pass_rate == pytest.approx((k - 1) / k)
    # The broken component's violations, and only they, are counted and classified.
    rules = Counter(
        v.rule
        for r in result.records
        for part in r.component_reports or []
        if not part.satisfied
        for v in part.violations
    )
    assert agg.violation_rules == dict(rules) and sum(agg.failure_classes.values()) >= len(rows)
    # Per row: every draw of a row as a component, and its own verdicts there.
    by_row = agg.composite.by_row
    assert sum(b.instances for b in by_row.values()) == k * len(rows)
    for pid, breakdown in by_row.items():
        verdicts = [
            part.satisfied
            for r in result.records
            if isinstance(r.instance, Composite) and r.component_reports is not None
            for part_id, part in zip(r.instance.procedure_ids, r.component_reports, strict=True)
            if part_id == pid
        ]
        assert breakdown.instances == breakdown.scored == len(verdicts)
        assert breakdown.pass_at_1 == pytest.approx(sum(verdicts) / len(verdicts))


def test_a_composite_passes_only_when_every_component_and_the_floor_do() -> None:
    met = Report(procedure="lipogram", satisfied=True, score=1.0, violations=[])
    half = Report(procedure="tautogram", satisfied=False, score=0.5, violations=[])
    assert passed([met, met], None) and not passed([met, half], None)
    assert not passed([met, met], LengthVerdict(words=50, floor=100, met=False))
    assert bench_score([half, half], LengthVerdict(words=50, floor=100, met=False)) == 0.125
    assert bench_score([met, half], None) == 0.5


def test_composite_repairs_are_numbered_by_component_and_recorded(few: list[Row]) -> None:
    result = _run(few, breaking_fake, 2, "medium", repair_rounds=1)
    assert result.manifest.feedback_template_version == FEEDBACK_TEMPLATE_VERSION
    for record in result.records:
        (repair,) = record.repairs
        assert repair.prompt.startswith(_COMPOSITE["en"]["lead"] + "\n")
        assert "Constraint 1: " in repair.prompt and "Constraint 2: " in repair.prompt
        # The fake answers feedback with a placeholder, which is checked by every component.
        assert repair.report is None and repair.component_reports is not None
        assert len(repair.component_reports) == 2
    assert result.aggregates.repair_at_k == [0.0, 0.0]


def test_a_composite_run_records_compose_and_its_versions(few: list[Row], tmp_path: Path) -> None:
    journal = tmp_path / "run.json.jsonl"
    result = _run(few, witness_fake, 3, "medium", journal=journal)
    m = result.manifest
    assert (m.compose, m.composition_version, m.composite_template_version) == (
        3,
        composition_version(),
        COMPOSITE_TEMPLATE_VERSION,
    )
    assert m.prompt_template_version == PROMPT_TEMPLATE_VERSION
    assert RunResult.model_validate_json(result.model_dump_json()) == result
    lines = journal.read_text(encoding="utf-8").splitlines()
    assert Manifest.model_validate_json(lines[0]).compose == 3
    assert [InstanceRecord.model_validate_json(line) for line in lines[1:]] == result.records


def test_a_record_refuses_reports_that_do_not_fit_its_instance(few: list[Row]) -> None:
    record = _run(few, witness_fake, 2, "easy").records[0]
    single = Report(procedure="lipogram", satisfied=True, score=1.0, violations=[])
    with pytest.raises(ValueError):
        InstanceRecord.model_validate({**record.model_dump(), "report": single.model_dump()})
    reports = record.model_dump()["component_reports"]
    with pytest.raises(ValueError):
        InstanceRecord.model_validate({**record.model_dump(), "component_reports": reports[:1]})


# --- k = 1 is today's benchmark, byte for byte -----------------------------------------------

#: The keys a single-row record, manifest and aggregate had before composites (K2): a k = 1
#: run must not gain one, set or unset.
SINGLE_ROW_RECORD_KEYS = {
    "instance", "row_external_proof", "family", "prompt", "completion", "error", "extraction",
    "report", "repairs", "length", "row_shape", "level_proof",
}  # fmt: skip
SINGLE_ROW_REPAIR_KEYS = {"prompt", "completion", "error", "extraction", "report", "length"}
SINGLE_ROW_MANIFEST_KEYS = {
    "bench_version", "denckring_provenance", "model_id", "backend", "sampling", "call_seed_rule",
    "seed", "n", "lang", "origin", "level", "word_floor", "levels_version",
    "prompt_template_version", "repair_rounds", "feedback_template_version", "word_source",
    "limit", "started_at", "finished_at", "python_version", "upstream_source", "bench_source",
    "taxonomy_version", "checker_versions",
}  # fmt: skip
SINGLE_ROW_AGGREGATE_KEYS = {
    "instances", "scored", "extraction", "error", "extraction_failure_rate", "refusal_rate",
    "server_stop_rate",
    "pass_at_1",
    "score_at_1", "pass_at_1_strict", "by_family", "by_proof", "checker_pass_at_1",
    "checker_score_at_1", "length_met_rate", "by_length", "by_shape", "by_level_proof",
    "truncated", "tokens_in", "tokens_out", "latency_mean_s", "violation_rules",
    "failure_classes", "repair_at_k", "repair_at_k_strict", "repairs", "repair_unscored",
    "repair_truncated", "repair_tokens_in", "repair_tokens_out",
}  # fmt: skip


@pytest.mark.parametrize("level", LEVELS)
def test_a_single_row_run_serialises_exactly_as_before_composites(
    rows: list[Row], level: Level
) -> None:
    model = FakeModel(lambda prompt: PLACEHOLDER)
    text = run(
        rows, model, PARAMS, lang="en", seed=1, n=1, origin="minted", limit=8, excluded=[],
        clock=lambda: CLOCK, repair_rounds=1, level=level,
    ).model_dump_json()  # fmt: skip
    explicit = run(
        rows, model, PARAMS, lang="en", seed=1, n=1, origin="minted", limit=8, excluded=[],
        clock=lambda: CLOCK, repair_rounds=1, level=level, compose=1,
    ).model_dump_json()  # fmt: skip
    assert explicit == text
    data = json.loads(text)
    assert set(data["manifest"]) == SINGLE_ROW_MANIFEST_KEYS
    assert set(data["aggregates"]) == SINGLE_ROW_AGGREGATE_KEYS
    for record in data["records"]:
        assert set(record) == SINGLE_ROW_RECORD_KEYS
        assert all(set(repair) == SINGLE_ROW_REPAIR_KEYS for repair in record["repairs"])
    assert any(record["repairs"] for record in data["records"])


#: `pre-repair-result.json` loaded and written (`RunResult.write`) by the bench at 0ceb120, the
#: last commit before composites; the fixture itself predates several aggregates, so a load
#: recomputes them and cannot equal its own text.
PRE_REPAIR_RESERIALISED = Path(__file__).parent / "data" / "pre-repair-result.reserialised.json"


def test_an_old_result_reserialises_byte_for_byte_as_before_composites(tmp_path: Path) -> None:
    result = RunResult.load(PRE_REPAIR)
    out = tmp_path / "result.json"
    result.write(out)
    assert out.read_bytes() == PRE_REPAIR_RESERIALISED.read_bytes()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert all(set(r) <= SINGLE_ROW_RECORD_KEYS for r in data["records"])


def test_estimated_is_dropped_from_old_reports_only(tmp_path: Path) -> None:
    """A schema-1.0 report predates `Report.estimated`, so writing it back adds no field; a
    report of a later schema keeps the computed field."""
    old = RunResult.load(PRE_REPAIR)
    out = tmp_path / "old.json"
    old.write(out)
    assert '"estimated"' not in out.read_text(encoding="utf-8")
    report = check("lipogram", "plain words", lang="en", forbidden="e")
    assert report.provenance is not None and report.provenance.schema_version != "1.0"
    assert '"estimated"' in report.model_dump_json()
    assert _without_later_keys(report.model_dump(mode="json")) == report.model_dump(mode="json")


def test_checkers_is_dropped_from_pre_1_3_reports_only(tmp_path: Path) -> None:
    result = RunResult.load(PRE_REPAIR)
    out = tmp_path / "r.json"
    result.write(out)
    assert '"checkers"' not in out.read_text(encoding="utf-8")


def test_a_fresh_run_writes_checkers_on_its_reports(few: list[Row], tmp_path: Path) -> None:
    result = _run(few, witness_fake, 2, "easy")
    out = tmp_path / "fresh.json"
    result.write(out)
    assert '"checkers"' in out.read_text(encoding="utf-8")


def test_an_old_result_keeps_its_float_form_when_rewritten(tmp_path: Path) -> None:
    """Dropping `estimated` rewrites the text, and the floats must keep pydantic's form: Python's
    `json` writes 0.00001 as 1e-05, which would change an old result's bytes."""
    text = PRE_REPAIR.read_text(encoding="utf-8")
    assert text.count('"score": 0.0,') >= 1
    source = tmp_path / "small.json"
    source.write_text(text.replace('"score": 0.0,', '"score": 0.00001,', 1), encoding="utf-8")
    out = tmp_path / "out.json"
    RunResult.load(source).write(out)
    written = out.read_text(encoding="utf-8")
    assert "0.00001" in written and "1e-05" not in written
    assert '"estimated"' not in written


# --- the floor and repairs, through the run (review I1, I2) --------------------------------


def _two_lexical(level: Level) -> Composite:
    """A lipogram + tautogram composite at `level` that composes and can have either component
    broken alone."""
    for seed in range(50):
        parts = (mint("lipogram", "en", seed, level), mint("tautogram", "en", seed, level))
        try:
            components, _ = compose(parts)
        except NoWitness:
            continue
        made = Composite(
            components=components, lang="en", level=level, seed=seed,
            word_floor=composite_floor(components), attempts=1,
        )  # fmt: skip
        try:
            broken_witness(made, 0), broken_witness(made, 1)
        except NoWitness:
            continue
        return made
    raise AssertionError("no lipogram + tautogram composite to test with")


def _row_map(rows: list[Row]) -> dict[str, Row]:
    return {r.procedure_id: r for r in rows}


def test_an_open_composite_answered_below_its_floor_fails_and_scores_by_length(
    rows: list[Row],
) -> None:
    made = _two_lexical("hard")
    assert made.word_floor == 300
    witness = composite_witness(made.components, "en")
    half = " ".join(witness.split()[:150])
    model = FakeModel(lambda prompt: PLACEHOLDER if is_feedback(prompt) else f"```\n{half}\n```")
    record = run_composite(made, _row_map(rows), model, PARAMS, repair_rounds=1)
    assert record.component_reports is not None
    assert all(part.satisfied for part in record.component_reports)
    assert record.length is not None and not record.length.met
    assert not passed(record.reports, record.length)
    assert bench_score(record.component_reports, record.length) == record.length.factor < 1
    agg = Aggregates.from_records([record], repair_rounds=1)
    assert agg.pass_at_1 == 0.0 and agg.checker_pass_at_1 == 1.0
    assert agg.failure_classes == {"length": 1}
    assert record.repairs[0].prompt.startswith(_COMPOSITE["en"]["floor_lead"] + "\n")


def test_a_repair_that_fixes_one_constraint_and_breaks_another_fails(rows: list[Row]) -> None:
    made = _two_lexical("medium")
    first, then = broken_witness(made, 0)[1], broken_witness(made, 1)[1]
    model = FakeModel(lambda prompt: f"```\n{then if is_feedback(prompt) else first}\n```")
    record = run_composite(made, _row_map(rows), model, PARAMS, repair_rounds=2)
    assert record.component_reports is not None
    assert [p.satisfied for p in record.component_reports] == [False, True]
    assert len(record.repairs) == 2
    for repair in record.repairs:
        assert repair.component_reports is not None
        assert [p.satisfied for p in repair.component_reports] == [True, False]
        assert not passed(repair.reports, repair.length)
    assert Aggregates.from_records([record], repair_rounds=2).repair_at_k == [0.0, 0.0, 0.0]


# --- the manifest and the records agree (review M5) ----------------------------------------


def test_a_result_refuses_records_that_do_not_match_its_compose(few: list[Row]) -> None:
    composite = json.loads(_run(few, witness_fake, 2, "easy").model_dump_json())
    single = json.loads(
        run(
            few, FakeModel(lambda prompt: PLACEHOLDER), PARAMS, lang="en", seed=1, n=1,
            origin="minted", limit=2, excluded=[], clock=lambda: CLOCK,
        ).model_dump_json()
    )  # fmt: skip
    assert RunResult.model_validate(composite).manifest.compose == 2
    assert RunResult.model_validate(single).manifest.compose is None
    as_three = {**composite, "manifest": {**composite["manifest"], "compose": 3}}
    with pytest.raises(ValueError, match="compose"):
        RunResult.model_validate(as_three)
    single_manifest = {**composite, "manifest": single["manifest"]}
    with pytest.raises(ValueError, match="compose"):
        RunResult.model_validate(single_manifest)
    mixed = {**single, "records": [*single["records"], composite["records"][0]]}
    with pytest.raises(ValueError, match="compose"):
        RunResult.model_validate(mixed)
