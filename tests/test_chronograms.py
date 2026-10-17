"""The chronogram suite (spec D11 §2): the draw and its redraw rule, the dynamic-programming
witness and its proof, the prompt's counting rule against the checker, the run, its distance
aggregates, the manifest, the snapshot and the CLI. The template's D6 guards are in
`test_templates.py`. No network."""

import hashlib
import json
import random
import statistics
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import versioned_snapshot
from denckring import Lang, all_procedures, check
from typer.testing import CliRunner

import denckring_bench.cli as cli_module
from denckring_bench import chronograms as chronograms_module
from denckring_bench.chronograms import (
    MAX_ATTEMPTS,
    PROCEDURE_ID,
    ROMAN,
    RUNGS,
    WRONG_TOTAL,
    YEARS,
    ChronogramMismatch,
    NoChronogramDraw,
    chronogram_key,
    chronogram_rows,
    constants,
    fewest_words,
    mint_chronogram,
    numeral_free_words,
    value,
    valued_choice,
    valued_words,
    witness,
)
from denckring_bench.cli import app
from denckring_bench.fakes import apply_fake, golden_fake, overshoot, overshoot_fake, witness_fake
from denckring_bench.levels import BELOW_WORD_FLOOR, count_words
from denckring_bench.lipograms import (
    LENGTHS,
    ladder_of,
    lipogram_rows,
    mint_length_lipogram,
    mint_lipogram,
)
from denckring_bench.manifest import Distance, Manifest, RunResult
from denckring_bench.mint import Instance, lexicon, mint, mintable_pool, rng_key
from denckring_bench.models import FakeModel, SamplingParams
from denckring_bench.prompts import (
    _FENCE_INSTRUCTION,
    CHRONOGRAM_TEMPLATE_VERSION,
    FEEDBACK_TEMPLATE_VERSION,
    render_feedback,
    render_prompt,
)
from denckring_bench.run import instance_seed, plan_instances, run
from denckring_bench.taxonomy import chronogram_rules, failure_class, mapped_rules
from denckring_bench.templates import (
    UnsetTemplateParameter,
    chronogram_template_path,
    chronogram_templates,
    render_hint,
)
from denckring_bench.transforms import transform_rows

#: Seeds per rung the proof and the draw tests run over.
PROOF_SEEDS = range(60)


def test_the_constants_are_spec_d11s() -> None:
    assert (RUNGS, YEARS, PROCEDURE_ID) == ((100, 150), (1000, 3000), "chronogram")


# --- what the checker counts, and what the prompt says it counts ------------------------------


def test_the_numeral_values_are_the_checkers_over_the_whole_lexicon() -> None:
    """`value` is the checker's total for every lexicon word, so the DP sums what it grades."""
    for word in lexicon("en"):
        total = check(PROCEDURE_ID, word, lang="en", year=1).metrics["total"]
        assert total == value(word), word


def _accented(letter: str) -> str:
    marks = ("\u0301", "\u0300", "\u0302", "\u0308", "\u030c", "\u0303")
    return next(f for m in marks if len(f := unicodedata.normalize("NFC", letter + m)) == 1)


@pytest.mark.parametrize("lang", ["en", "de"])
@pytest.mark.parametrize("letter", sorted(ROMAN))
def test_the_checker_counts_each_numeral_in_any_case_or_accented_form(
    letter: str, lang: Lang
) -> None:
    """Ruling R102: the prompt says "in any case or accented form"; the checker folds both. The
    German prompt says "in Groß- oder Kleinschreibung" (spec D18), which the same fold holds."""
    for shown in (letter, letter.upper(), _accented(letter), _accented(letter.upper())):
        report = check(PROCEDURE_ID, f"ab{shown}ab", lang=lang, year=1)
        assert report.metrics["total"] == ROMAN[letter], shown


def test_the_checker_adds_and_never_subtracts_and_digits_count_nothing() -> None:
    """Ruling R102: "never subtract, so "iv" counts 6"; "Digits count toward neither the total
    nor the words"."""
    assert check(PROCEDURE_ID, "iv", lang="en", year=6).satisfied
    assert check(PROCEDURE_ID, "xl mcm", lang="en", year=2160).satisfied
    assert check(PROCEDURE_ID, "2026 MMXXVI", lang="en", year=2026).satisfied
    assert count_words("ab 2026 cd", "en") == 2


def test_the_prompt_states_every_value_and_the_counting_rule() -> None:
    template = chronogram_templates("en")[PROCEDURE_ID]
    for letter, worth in ROMAN.items():
        assert f"{letter} as {worth}" in template, letter
    for rule in ("any case or accented form", "never subtract", '"iv" counts 6', "Digits"):
        assert rule in template, rule
    assert "at least {words} words" in template and "exactly {year}" in template


# --- the draw --------------------------------------------------------------------------------


@pytest.mark.parametrize("words", RUNGS)
def test_every_draw_is_a_year_in_range(words: int) -> None:
    for seed in PROOF_SEEDS:
        year = mint_chronogram(words, "en", seed).params["year"]
        assert YEARS[0] <= year <= YEARS[1] and isinstance(year, int)


def test_one_seed_asks_for_the_same_year_at_every_rung() -> None:
    """Paired rungs: W is not in the generator's key, so length is all that varies."""
    for seed in range(20):
        years = {mint_chronogram(w, "en", seed).params["year"] for w in RUNGS}
        assert len(years) == 1, seed


def test_minting_is_deterministic_and_varies_across_seeds() -> None:
    assert mint_chronogram(100, "en", 7) == mint_chronogram(100, "en", 7)
    assert len({mint_chronogram(100, "en", s).params["year"] for s in range(20)}) > 1


def test_the_year_is_the_first_unrejected_draw_of_the_suites_generator() -> None:
    for seed in range(10):
        rng = random.Random(chronogram_key(seed, "en"))
        assert mint_chronogram(150, "en", seed).params["year"] == rng.randint(*YEARS)


def test_the_suite_has_its_own_generator() -> None:
    assert "chronograms" not in all_procedures()
    assert chronogram_key(1, "en") not in {rng_key(pid, "en", 1) for pid in all_procedures()}


def test_a_year_without_a_witness_is_redrawn_from_the_same_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ruling R101: a Y no sum of valued words reaches within the floor is redrawn, seeded."""
    calls: list[int] = []
    real = chronograms_module.reachable

    def none_at_first(year: int, words: int, lang: Any) -> bool:
        calls.append(year)
        return len(calls) > 3 and real(year, words, lang)

    monkeypatch.setattr(chronograms_module, "reachable", none_at_first)
    instance = mint_chronogram(100, "en", 5)
    rng = random.Random(chronogram_key(5, "en"))
    draws = [rng.randint(*YEARS) for _ in range(4)]
    assert calls[:4] == draws, "redrawn from the same generator"
    assert instance.params["year"] == draws[3]


def test_exhausting_the_attempts_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def never(year: int, words: int, lang: Any) -> bool:
        calls.append(year)
        return False

    monkeypatch.setattr(chronograms_module, "reachable", never)
    with pytest.raises(NoChronogramDraw):
        mint_chronogram(100, "en", 1)
    assert len(calls) == MAX_ATTEMPTS


def test_a_sum_too_long_for_the_floor_is_no_witness() -> None:
    """`reachable` admits a sum of at most W valued words (the filler may be none), no more."""
    best = fewest_words("en")
    year = next(y for y in range(*YEARS) if best[y] == 3)
    assert chronograms_module.reachable(year, 3, "en")
    assert not chronograms_module.reachable(year, 2, "en")
    assert not chronograms_module.reachable(YEARS[1] + 1, 150, "en"), "beyond the table"


@pytest.mark.parametrize("words", RUNGS)
def test_every_year_in_range_has_a_witness_at_every_rung(words: int) -> None:
    """Ruling R101's redraw is a guard, not a filter: were some Y unreachable, a lexicon change
    would redraw it per rung and unpair the rungs silently. This fails first."""
    low, high = YEARS
    missing = [y for y in range(low, high + 1) if not chronograms_module.reachable(y, words, "en")]
    assert not missing, f"years without a witness at {words} words: {missing[:10]}"


def test_a_chronogram_instance_has_no_lipogram_ladder() -> None:
    """Review V3 minor 1: a chronogram carries a rung (`words`) but is on no ladder."""
    with pytest.raises(ValueError, match="only a lipogram instance"):
        ladder_of(mint_chronogram(100, "en", 1))
    assert ladder_of(mint_length_lipogram(LENGTHS[0], "en", 1)) == "length"
    assert ladder_of(mint_lipogram(2, "en", 1)) == "size"


@pytest.mark.parametrize("words", [0, 99, 151])
def test_a_rung_off_the_ladder_is_refused(words: int) -> None:
    with pytest.raises(ValueError):
        mint_chronogram(words, "en", 1)


# --- the dynamic programme and the witness ---------------------------------------------------


def test_the_lexicon_has_numeral_free_words_and_valued_words() -> None:
    free = numeral_free_words("en")
    assert free and all(value(w) == 0 for w in free)
    for worth, words in valued_words("en").items():
        assert worth > 0 and all(value(w) == worth for w in words)
    assert sum(map(len, valued_words("en").values())) + len(free) == len(lexicon("en"))


def test_the_programme_finds_the_fewest_words_for_every_total() -> None:
    """Against a breadth-first search over sums of valued words, every total up to 400."""
    values = sorted(valued_words("en"))
    top = 400
    level: dict[int, int] = {0: 0}
    frontier = {0}
    while frontier:
        frontier = {t + v for t in frontier for v in values if t + v <= top} - set(level)
        depth = max(level.values()) + 1
        level.update(dict.fromkeys(frontier, depth))
    best = fewest_words("en")
    assert [best[t] for t in range(top + 1)] == [level.get(t) for t in range(top + 1)]


@pytest.mark.parametrize("words", RUNGS)
def test_every_witness_passes_the_checker_at_exactly_its_floor(words: int) -> None:
    for seed in PROOF_SEEDS:
        instance = mint_chronogram(words, "en", seed)
        text = witness(instance)
        assert check(PROCEDURE_ID, text, lang="en", **instance.params).satisfied, (words, seed)
        assert count_words(text, "en") == words
        valued = valued_choice(instance)
        assert sum(map(value, valued)) == instance.params["year"]
        assert len(valued) == fewest_words("en")[instance.params["year"]], "the fewest words"
        rest = list(text.split())
        for word in valued:
            rest.remove(word)
        assert set(rest) <= set(numeral_free_words("en"))


def test_the_witness_is_seeded_by_the_instance() -> None:
    assert witness(mint_chronogram(100, "en", 1)) == witness(mint_chronogram(100, "en", 1))
    texts = {witness(mint_chronogram(100, "en", seed)) for seed in range(10)}
    assert len(texts) == 10


def test_a_witness_failure_at_minting_is_an_error_never_a_redraw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def wrong(instance: Instance) -> str:
        calls.append(int(instance.params["year"]))
        return " ".join(["mim"] * 150)

    monkeypatch.setattr(chronograms_module, "witness", wrong)
    with pytest.raises(ChronogramMismatch):
        mint_chronogram(150, "en", 1)
    assert len(calls) == 1, "one proof attempt, no redraw"


def test_a_short_witness_fails_the_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    instance = mint_chronogram(100, "en", 1)
    monkeypatch.setattr(chronograms_module, "count_words", lambda text, lang: 99)
    with pytest.raises(ChronogramMismatch):
        chronograms_module.prove(instance)


# --- the instance and the prompt -------------------------------------------------------------


def test_a_chronogram_instance_serialises_with_its_suite_and_rung() -> None:
    instance = mint_chronogram(150, "en", 1)
    data = json.loads(instance.model_dump_json())
    assert (data["suite"], data["words"], data["word_floor"]) == ("chronogram", 150, None)
    assert Instance.model_validate_json(instance.model_dump_json()) == instance
    pool = json.loads(mint(PROCEDURE_ID, "en", 1).model_dump_json())
    assert "suite" not in pool and "words" not in pool


@pytest.mark.parametrize(
    "change",
    [
        {"params": {}},
        {"params": {"year": "2026"}},
        {"params": {"year": True}},
        {"params": {"year": 2026, "fold_diacritics": False}},
        {"words": None},
        {"words": 0},
        {"origin": "fixture", "seed": None},
        {"level": "hard", "word_floor": 300},
    ],
)
def test_a_chronogram_instance_is_minted_at_easy_with_a_year_and_a_rung(
    change: dict[str, Any],
) -> None:
    good = mint_chronogram(100, "en", 1).model_dump()
    Instance.model_validate(good)
    with pytest.raises(ValueError):
        Instance.model_validate({**good, **change})


@pytest.mark.parametrize("words", RUNGS)
def test_the_prompt_is_the_task_with_its_floor_then_the_fence_instruction(words: int) -> None:
    instance = mint_chronogram(words, "en", 3)
    task = render_hint(PROCEDURE_ID, "en", instance.params, suite="chronogram",
                       stated={"words": words})  # fmt: skip
    assert render_prompt(instance) == f"{task}\n\n{_FENCE_INSTRUCTION['en']}"
    assert f"at least {words} words" in task
    assert f"exactly {instance.params['year']}." in task


def test_the_floor_is_stated_not_a_parameter() -> None:
    with pytest.raises(UnsetTemplateParameter) as raised:
        render_hint(PROCEDURE_ID, "en", {"year": 2026}, suite="chronogram")
    assert raised.value.param == "words"


def test_the_constraints_prompt_of_the_same_row_is_unchanged() -> None:
    assert PROCEDURE_ID in {row.procedure_id for row in mintable_pool("en")[0]}
    instance = mint(PROCEDURE_ID, "en", 1)
    assert instance.suite is None and "at least" not in render_prompt(instance)


def test_the_pinned_constants_cover_the_lexicon(monkeypatch: pytest.MonkeyPatch) -> None:
    before = constants()
    monkeypatch.setattr(chronograms_module, "lexicon", lambda lang: lexicon(lang)[1:])
    assert constants() != before


def _chronogram_digest() -> str:
    path = chronogram_template_path("en")
    pinned = json.dumps(constants(), sort_keys=True)
    return hashlib.sha256(path.read_bytes() + b"\0" + pinned.encode()).hexdigest()


def test_chronogram_text_and_draws_are_pinned_to_their_version() -> None:
    """The version covers the template file and the drawing constants; the draw and witness
    code are covered by the snapshot below."""
    assert (CHRONOGRAM_TEMPLATE_VERSION, _chronogram_digest()) == (
        "1",
        "b490387468937a3ba301ca15cd3bc23e2bb84a2ba208a16640f5b1fbda7dec8c",
    ), "chronogram text or draws changed: bump CHRONOGRAM_TEMPLATE_VERSION and update this pin"


#: Every rung, seeds `SNAPSHOT_SEEDS`: each instance's JSON, its prompt and its witness's
#: valued words, with the pinned digest, written at the version it records, with an append-only
#: history. Regenerate after a deliberate change, with the version bumped first:
#: `uv run python -c "import test_chronograms as t; t.write_snapshot()"` from `tests/`.
SNAPSHOT = Path(__file__).parent / "data" / "chronogram-snapshot.json"
SNAPSHOT_SEEDS = (1, 2)


def _snapshot_versions() -> dict[str, str]:
    return {"chronogram_template_version": CHRONOGRAM_TEMPLATE_VERSION}


def _snapshot() -> dict[str, Any]:
    entries = [
        {
            "instance": json.loads(i.model_dump_json()),
            "prompt": render_prompt(i),
            "valued_words": valued_choice(i),
            "witness_sha256": hashlib.sha256(witness(i).encode()).hexdigest(),
        }
        for words in RUNGS
        for seed in SNAPSHOT_SEEDS
        for i in [mint_chronogram(words, "en", seed)]
    ]
    return {"text": {"template_and_constants": _chronogram_digest()}, "entries": entries}


def write_snapshot() -> None:
    versioned_snapshot.write(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_chronogram_instances_and_prompts_match_their_snapshot() -> None:
    versioned_snapshot.check(SNAPSHOT, _snapshot_versions(), _snapshot())


# --- the run ---------------------------------------------------------------------------------

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 3, tzinfo=UTC)


def _plan(n: int = 1, seed: int = 1) -> list[Instance]:
    plan = plan_instances(
        chronogram_rows("en")[0], lang="en", seed=seed, n=n, origin="minted", suite="chronogram"
    )
    assert all(isinstance(i, Instance) for i in plan)
    return list(plan)


def _run(fake: Any, *, n: int = 1, repair_rounds: int = 0) -> RunResult:
    model: FakeModel = fake(_plan(n))
    return run(
        chronogram_rows("en")[0], model, PARAMS, lang="en", seed=1, n=n, origin="minted",
        limit=None, excluded=[], clock=lambda: CLOCK, repair_rounds=repair_rounds,
        suite="chronogram",
    )  # fmt: skip


def _answering(texts: Callable[[int, Instance], str]) -> Callable[[list[Instance]], FakeModel]:
    def build(plan: list[Instance]) -> FakeModel:
        responses = {render_prompt(t): f"```\n{texts(i, t)}\n```" for i, t in enumerate(plan)}
        return FakeModel(lambda p: responses[p], id="answering")

    return build


def test_the_suite_has_one_row_proven_by_construction() -> None:
    rows, excluded = chronogram_rows("en")
    assert [r.procedure_id for r in rows] == [PROCEDURE_ID] and excluded == []
    assert not rows[0].external_proof
    # German has its own template (spec D18, R192); French has none.
    rows, excluded = chronogram_rows("de")
    assert [r.procedure_id for r in rows] == [PROCEDURE_ID] and excluded == []
    rows, excluded = chronogram_rows("fr")
    assert rows == [] and [e.procedure_id for e in excluded] == [PROCEDURE_ID]


def test_a_language_without_the_chronogram_template_is_excluded_with_its_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A language that offers the row but has no chronogram template is `no_prompt_hint`."""
    import denckring_bench.mint as mint_module
    import denckring_bench.templates as templates_module

    monkeypatch.setattr(templates_module, "chronogram_templates", lambda lang: {})
    mint_module.placeholder_schemas.cache_clear()  # a cached lookup would bypass the patch
    try:
        rows, excluded = chronogram_rows("de")
    finally:
        mint_module.placeholder_schemas.cache_clear()
    assert rows == [] and [e.procedure_id for e in excluded] == [PROCEDURE_ID]
    assert excluded[0].reason.startswith("no_prompt_hint"), excluded[0].reason


def test_the_plan_is_each_seeds_every_rung_in_turn() -> None:
    """Ruling R134: seed-major, so one seed's rungs are adjacent and a limit keeps them."""
    plan = _plan(n=3, seed=7)
    assert [i.words for i in plan] == [w for _ in range(3) for w in RUNGS]
    assert plan == [mint_chronogram(w, "en", instance_seed(7, k)) for k in range(3) for w in RUNGS]


@pytest.mark.parametrize("change", [{"level": "medium"}, {"compose": 2}, {"origin": "fixture"}])
def test_chronograms_are_minted_easy_and_not_composed(change: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {"lang": "en", "seed": 1, "n": 1, "origin": "minted"}
    with pytest.raises(ValueError, match="chronograms"):
        plan_instances(chronogram_rows("en")[0], **{**kwargs, **change}, suite="chronogram")


def test_the_chronogram_plan_refuses_another_row() -> None:
    with pytest.raises(ValueError, match="one row"):
        plan_instances(lipogram_rows("en")[0], lang="en", seed=1, n=1, origin="minted",
                       suite="chronogram")  # fmt: skip


def test_the_witness_fake_passes_everything_at_distance_zero() -> None:
    result = _run(witness_fake, n=2)
    agg = result.aggregates
    assert (agg.instances, agg.pass_at_1, agg.pass_at_1_strict) == (2 * len(RUNGS), 1, 1)
    assert agg.chronogram is not None and set(agg.chronogram.by_words) == {str(w) for w in RUNGS}
    for words, rung in agg.chronogram.by_words.items():
        assert (rung.floor, rung.instances, rung.pass_at_1) == (int(words), 2, 1.0)
        assert rung.pass_at_1_low is not None and rung.pass_at_1_high == 1.0
        assert rung.distance.signed_median == 0 and rung.distance.absolute_mean == 0
    assert agg.chronogram.exact_total_rate == 1.0
    assert agg.pass_at_1_low is not None and agg.pass_at_1_high == 1.0
    for record in result.records:
        assert record.length is not None and record.length.met and record.length.ceiling is None
        assert isinstance(record.instance, Instance)
        assert record.length.floor == record.instance.words
        assert (record.row_shape, record.level_proof) == ("open", None)
    assert set(agg.by_proof) == {"constructed"} and agg.by_level_proof == {}


def test_the_overshoot_fake_fails_everything_one_above_the_year() -> None:
    result = _run(overshoot_fake, n=2)
    agg = result.aggregates
    assert agg.pass_at_1 == 0.0 and agg.scored == 2 * len(RUNGS)
    assert agg.violation_rules == {WRONG_TOTAL: 2 * len(RUNGS)}
    assert agg.failure_classes == {failure_class(WRONG_TOTAL): 2 * len(RUNGS)}
    assert agg.chronogram is not None
    distance = agg.chronogram.distance
    assert (distance.answers, distance.signed_median, distance.signed_mean) == (4, 1, 1)
    assert (distance.absolute_median, distance.absolute_mean) == (1, 1)
    assert agg.pass_at_1_low == 0.0 and agg.chronogram.exact_total_rate == 0.0


def test_wrong_total_is_the_rule_the_installed_checker_emits() -> None:
    (instance,) = _plan()[:1]
    report = check(PROCEDURE_ID, overshoot(instance), lang="en", **instance.params)
    assert [v.rule for v in report.violations] == [WRONG_TOTAL]
    assert report.metrics["total"] == instance.params["year"] + 1


def test_the_distance_is_signed_and_absolute_medians_and_means() -> None:
    """Answers totalling Y - 30, Y + 10, Y and Y + 200 in plan order (seed 0 at 100 and 150
    words, then seed 1): each a witness for that total."""
    offsets = [-30, 10, 0, 200]

    def text(i: int, t: Instance) -> str:
        year = int(t.params["year"]) + offsets[i]
        return witness(t.model_copy(update={"params": {"year": year}}))

    agg = _run(_answering(text), n=2).aggregates
    assert agg.chronogram is not None
    distance = agg.chronogram.distance
    assert distance.signed_mean == statistics.fmean(offsets)
    assert distance.signed_median == statistics.median(offsets)
    assert distance.absolute_mean == statistics.fmean(map(abs, offsets))
    assert distance.absolute_median == statistics.median(map(abs, offsets))
    assert agg.pass_at_1 == 0.25
    by_words = agg.chronogram.by_words
    assert by_words["100"].distance.signed_mean == statistics.fmean(offsets[0::2])
    assert by_words["150"].distance.signed_mean == statistics.fmean(offsets[1::2])


def test_a_distance_needs_a_whole_total() -> None:
    record = _run(witness_fake).records[0]
    assert record.report is not None
    bad = record.report.model_copy(update={"metrics": {**record.report.metrics, "total": 2.5}})
    with pytest.raises(ValueError, match="whole number"):
        Distance.from_records([record.model_copy(update={"report": bad})])
    assert Distance.from_records([]).signed_median is None


def test_the_floor_is_graded_and_has_no_ceiling() -> None:
    """Ruling R100: at least W words, no ceiling. A short exact answer fails with
    `below_word_floor`; a long one passes."""

    def short_or_long(i: int, t: Instance) -> str:
        words = witness(t).split()
        valued = valued_choice(t)
        if i == 0:
            return " ".join(valued)  # the exact total in a handful of words
        return " ".join([*words, *numeral_free_words("en")[:500]])

    agg = _run(_answering(short_or_long)).aggregates
    assert agg.pass_at_1 == 0.5 and agg.checker_pass_at_1 == 1.0
    assert agg.violation_rules == {BELOW_WORD_FLOOR: 1}


def test_a_chronogram_repair_is_the_constraints_feedback() -> None:
    """Ruling R103: the feedback gives the year and the answer's total, no answer."""
    result = _run(overshoot_fake, repair_rounds=1)
    assert result.manifest.feedback_template_version == FEEDBACK_TEMPLATE_VERSION
    for record in result.records:
        (repair,) = record.repairs
        assert record.report is not None and isinstance(record.instance, Instance)
        assert repair.prompt == render_feedback(record.report, "en", record.length)
        year = record.instance.params["year"]
        assert WRONG_TOTAL in repair.prompt and str(year) in repair.prompt
        assert str(year + 1) in repair.prompt
    assert result.aggregates.repair_at_k == [0.0, 0.0]


# --- the manifest and the result -------------------------------------------------------------


def test_a_chronogram_run_records_its_suite_version_and_constants() -> None:
    result = _run(witness_fake)
    m = result.manifest
    assert (m.suite, m.chronogram_template_version) == ("chronogram", CHRONOGRAM_TEMPLATE_VERSION)
    assert m.chronogram_constants == constants()
    assert m.word_floor is None, "a floor per rung"
    assert (m.lipogram_template_version, m.ladder, m.letter_frequencies_version) == (None,) * 3
    assert m.word_source == chronograms_module.word_source("en")
    assert RunResult.model_validate_json(result.model_dump_json()) == result


_CHRONOGRAM_MANIFEST = ("chronogram_template_version", "chronogram_constants")


def test_other_suites_results_gain_no_chronogram_keys() -> None:
    rows = mintable_pool("en")[0][:3]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted")
    constraints = run(
        rows, golden_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK,
    )  # fmt: skip
    rows = transform_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="transforms")
    transforms = run(
        rows, apply_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK, suite="transforms",
    )  # fmt: skip
    rows = lipogram_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="lipograms")
    lipograms = run(
        rows, witness_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK, suite="lipograms",
    )  # fmt: skip
    for result in (constraints, transforms, lipograms):
        data = json.loads(result.model_dump_json())
        assert not set(_CHRONOGRAM_MANIFEST) & set(data["manifest"])
        assert "chronogram" not in data["aggregates"]
    for result in (constraints, transforms):
        data = json.loads(result.model_dump_json())
        assert not {"pass_at_1_low", "pass_at_1_high"} & set(data["aggregates"])
    chronogram = json.loads(_run(witness_fake).model_dump_json())
    assert set(_CHRONOGRAM_MANIFEST) <= set(chronogram["manifest"])
    assert {"chronogram", "pass_at_1_low", "pass_at_1_high"} <= set(chronogram["aggregates"])
    lipogram_only = {"by_size", "letter_avoidance", "by_words", "slip_rate", "by_row"}
    assert not lipogram_only & set(chronogram["aggregates"])


@pytest.mark.parametrize(
    "change",
    [
        {"suite": None},
        {"chronogram_template_version": None},
        {"chronogram_constants": None},
        {"chronogram_constants": {"years": [1000, 3000]}},
        {"suite": "lipograms"},
        {"level": "hard"},
        {"word_floor": 100},
        {"compose": 2, "composition_version": "x", "composite_template_version": "1"},
    ],
)  # fmt: skip
def test_a_manifest_refuses_an_inconsistent_chronogram_suite(change: dict[str, Any]) -> None:
    manifest = _run(witness_fake).manifest.model_dump()
    Manifest.model_validate(manifest)
    with pytest.raises(ValueError):
        Manifest.model_validate({**manifest, **change})


def test_a_constraints_manifest_refuses_chronogram_fields() -> None:
    manifest = _run(witness_fake).manifest.model_dump()
    clean = {k: v for k, v in manifest.items() if k not in ("suite", *_CHRONOGRAM_MANIFEST)}
    Manifest.model_validate(clean)
    for name in _CHRONOGRAM_MANIFEST:
        with pytest.raises(ValueError, match="go together"):
            Manifest.model_validate({**clean, name: manifest[name]})


def test_a_result_refuses_records_off_its_rungs_or_floor() -> None:
    data = json.loads(_run(witness_fake).model_dump_json())
    record = data["records"][0]
    stray = {**record, "instance": {**record["instance"], "words": 120}}
    with pytest.raises(ValueError, match="rung"):
        RunResult.model_validate({**data, "records": [stray]})
    for change in ({"floor": record["length"]["floor"] + 1}, {"ceiling": 500}):
        length = {**record["length"], **change}
        with pytest.raises(ValueError, match="floor"):
            RunResult.model_validate({**data, "records": [{**record, "length": length}]})
    bare = {k: v for k, v in data["manifest"].items() if k not in ("suite", *_CHRONOGRAM_MANIFEST)}
    with pytest.raises(ValueError, match="suite"):
        RunResult.model_validate({**data, "manifest": bare})


# --- the taxonomy ----------------------------------------------------------------------------


def test_every_rule_the_chronogram_row_can_emit_is_mapped() -> None:
    rules = chronogram_rules("en")
    assert WRONG_TOTAL in rules
    unmapped = rules - mapped_rules()
    assert not unmapped, f"add to data/failure_classes.toml: {sorted(unmapped)}"


# --- the CLI ---------------------------------------------------------------------------------


def test_a_fake_chronogram_run_passes_and_says_so(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "chronogram", "--n", "2"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "suite=chronogram word floors=100,150" in result.output
    assert "pass@1=1.000" in result.output and "extraction failure rate=0.000" in result.output
    for words in RUNGS:
        assert f"rung {words} words: scored=2 pass@1=1.000" in result.output
    assert "exact total (floor ignored)=1.000" in result.output
    assert "distance from the year: median +0.0 mean +0.0" in result.output
    assert "failure classes: none" in result.output
    assert "pass@1 by shape" not in result.output and "level proof" not in result.output
    loaded = RunResult.load(out)
    assert loaded.manifest.suite == "chronogram" and len(loaded.records) == 2 * len(RUNGS)


def test_the_chronogram_summary_prints_the_distance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli_module._summary(_run(overshoot_fake), tmp_path / "result.json")
    out = capsys.readouterr().out
    assert "distance from the year: median +1.0 mean +1.0, absolute median 1.0 mean 1.0" in out
    assert f"failure classes: {failure_class(WRONG_TOTAL)}={len(RUNGS)}" in out


@pytest.mark.parametrize(
    ("extra", "hint"),
    [
        (["--compose", "2"], "--compose"),
        (["--fixture-params"], "--fixture-params"),
        (["--level", "medium"], "--level"),
        (["--ladder", "length"], "--ladder"),
    ],
)
def test_chronograms_with_compose_fixtures_a_level_or_a_ladder_is_a_usage_error(
    tmp_path: Path, extra: list[str], hint: str
) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "chronogram", *extra, "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and hint in result.output and not out.exists()


def test_a_failed_draw_at_plan_time_is_a_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chronograms_module, "reachable", lambda year, words, lang: False)
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "chronogram", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and isinstance(result.exception, SystemExit)
    output = " ".join(result.output.split())
    assert "error: cannot plan --suite chronogram" in output and "nothing written" in output
    assert not out.exists() and not out.with_name(out.name + ".jsonl").exists()
