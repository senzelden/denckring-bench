"""The word-positions suite (spec D11 §6): the checkers' word reading and what the prompt says of
it, the eligible letters and the draw, the witness and its proof, the run, its aggregates by
kind and length and the paired gap, the manifest, the snapshot and the CLI. The templates' D6
guards are in `test_templates.py`. No network."""

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import versioned_snapshot
from denckring import all_procedures, check, get, get_pack
from typer.testing import CliRunner

import denckring_bench.cli as cli_module
from denckring_bench import positions as positions_module
from denckring_bench.cli import app
from denckring_bench.fakes import apply_fake, golden_fake, misplaced_fake, witness_fake
from denckring_bench.lipograms import lipogram_rows
from denckring_bench.manifest import Manifest, PairedGap, RunResult
from denckring_bench.mint import Instance, lexicon, mint, mintable_pool, rng_key
from denckring_bench.models import FakeModel, SamplingParams
from denckring_bench.positions import (
    KINDS,
    LENGTHS,
    MIN_TARGET_WORD,
    MIN_WORDS,
    POSITION,
    UNIT,
    NoPositionsDraw,
    PositionsMismatch,
    constants,
    draw_target,
    draw_target_words,
    eligible_letters,
    mint_positions,
    misplaced,
    positional_words,
    positions_key,
    positions_rows,
    shared_letters,
    target_word_pool,
    witness,
    witness_key,
    witness_words,
)
from denckring_bench.prompts import (
    _FENCE_INSTRUCTION,
    FEEDBACK_TEMPLATE_VERSION,
    POSITIONS_TEMPLATE_VERSION,
    render_feedback,
    render_prompt,
)
from denckring_bench.run import instance_seed, plan_instances, run
from denckring_bench.stats import mcnemar_exact_p
from denckring_bench.taxonomy import failure_class, mapped_rules, positions_rules
from denckring_bench.templates import (
    positions_template_path,
    positions_templates,
    render_hint,
    show_spelled,
)
from denckring_bench.transforms import transform_rows

#: Seeds per kind and length the proof and draw tests run over.
PROOF_SEEDS = range(40)

WRONG_LETTER = "wrong_letter"


def test_the_constants_are_spec_d11s() -> None:
    assert (KINDS, LENGTHS, MIN_WORDS, UNIT) == (("telestich", "acrostic"), (40, 60), 9, "word")


# --- the checkers, and what the prompt says they read ----------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_the_installed_checker_takes_a_word_unit_and_a_target(kind: str) -> None:
    """The brief's precondition: the word reading exists upstream as the spec names it."""
    fields = get(kind).params_model().model_fields
    assert {"target", "unit"} <= set(fields)
    assert fields["target"].is_required()
    assert "word" in str(fields["unit"].annotation)


@pytest.mark.parametrize("kind", KINDS)
def test_the_kind_reads_the_letter_the_suite_says(kind: str) -> None:
    """`POSITION` is the checker's own `letter_index`, and every lexicon word put alone as a
    one-letter target's text passes with its letter in that position."""
    assert type(get(kind)).letter_index == POSITION[kind]  # type: ignore[attr-defined]
    for word in lexicon("en")[::37]:
        letter = word[POSITION[kind]]
        assert check(kind, word, lang="en", target=letter, unit=UNIT).satisfied, word


@pytest.mark.parametrize("kind", KINDS)
def test_the_prompts_word_rule_is_the_checkers(kind: str) -> None:
    """The template's claims: an apostrophe between letters keeps one word ("don't"), a
    hyphen splits ("well-known" is two words), numerals are no words, case and accents do not
    matter; and the text must have exactly as many words as the target has letters."""
    template = positions_templates("en")[kind]
    for claim in ('("don\'t")', '("well-known" is two words)', "numerals are not words",
                  "Case and accents do not matter", "exactly {words} words"):  # fmt: skip
        assert claim in template, claim

    def passes(text: str, target: str) -> bool:
        return check(kind, text, lang="en", target=target, unit=UNIT).satisfied

    at = POSITION[kind]
    assert passes("don't", "don't"[at]) and not passes("don't", "dn"[at:] or "dn")
    assert passes("well-known", "wk" if at == 0 else "ln")
    assert passes("cat 1999 dog", "cd" if at == 0 else "tg")
    assert passes("ÉCLAIR Naïve", "en" if at == 0 else "re")
    assert '("3rd" is the word "rd", "U.S." is two words)' in template
    assert passes("3rd", "r" if at == 0 else "d") and passes("U.S.", "us")
    assert "write numbers as words and avoid abbreviations" in template
    assert not passes("cat dog cow", "cd" if at == 0 else "tg"), "an extra word fails"
    assert not passes("cat", "cd" if at == 0 else "tg"), "a missing word fails"


@pytest.mark.parametrize("kind", KINDS)
def test_the_rules_the_checker_emits_are_mapped(kind: str) -> None:
    report = check(kind, "cat dog cow", lang="en", target="xyzw", unit=UNIT)
    rules = {v.rule for v in report.violations}
    assert rules == {WRONG_LETTER, "missing_unit"}
    report = check(kind, "cat dog cow", lang="en", target="x", unit=UNIT)
    assert {v.rule for v in report.violations} == {WRONG_LETTER, "extra_unit"}


def test_every_rule_the_positions_rows_can_emit_is_mapped() -> None:
    rules = positions_rules("en")
    assert {WRONG_LETTER, "missing_unit", "extra_unit"} <= rules
    unmapped = rules - mapped_rules()
    assert not unmapped, f"add to data/failure_classes.toml: {sorted(unmapped)}"


# --- the eligible letters and the draw -------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_the_words_are_grouped_by_the_letter_the_kind_reads(kind: str) -> None:
    groups = positional_words(kind, "en")
    assert sum(map(len, groups.values())) == len(lexicon("en"))
    for letter, words in groups.items():
        assert words and all(w[POSITION[kind]] == letter for w in words), letter


@pytest.mark.parametrize("kind", KINDS)
def test_a_letter_is_eligible_exactly_when_it_has_min_words_words(kind: str) -> None:
    counts = Counter(w[POSITION[kind]] for w in lexicon("en"))
    expected = {c for c in get_pack("en").alphabet() if counts[c] >= MIN_WORDS}
    assert set(eligible_letters(kind, "en")) == expected
    assert len(eligible_letters(kind, "en")) > 1, "a misplaced answer needs another letter"


def test_the_shared_letters_are_those_eligible_for_every_kind() -> None:
    """Ruling R132: a target is drawn from the letters both kinds can write."""
    both = set.intersection(*(set(eligible_letters(kind, "en")) for kind in KINDS))
    assert set(shared_letters("en")) == both and len(both) > 1
    assert constants()["letters"] == {"en": "".join(shared_letters("en"))}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("length", LENGTHS)
def test_every_target_is_its_length_of_shared_letters(kind: str, length: int) -> None:
    for seed in PROOF_SEEDS:
        target = mint_positions(kind, length, "en", seed).params["target"]
        assert len(target) == length and set(target) <= set(shared_letters("en"))


@pytest.mark.parametrize("length", LENGTHS)
def test_one_seed_gives_both_kinds_the_same_target_and_their_own_words(length: int) -> None:
    """Ruling R132: the kind is not in the draw's key, so the gap is the position's alone;
    each kind's witness words are its own."""
    for seed in range(10):
        telestich, acrostic = (mint_positions(kind, length, "en", seed) for kind in KINDS)
        assert telestich.params["target"] == acrostic.params["target"]
        assert witness_words(telestich) != witness_words(acrostic)


@pytest.mark.parametrize("length", LENGTHS)
def test_the_target_is_pool_words_totalling_exactly_the_rung(length: int) -> None:
    pool = set(target_word_pool("en"))
    for seed in range(200):  # never stuck, never over
        words = draw_target_words(length, "en", seed)
        assert all(w in pool for w in words)
        assert sum(map(len, words)) == length
        assert min(map(len, words)) >= MIN_TARGET_WORD
        assert draw_target(length, "en", seed) == "".join(words)


def test_the_40_rungs_words_are_the_60_rungs_prefix() -> None:
    for seed in range(50):
        short, long = draw_target_words(40, "en", seed), draw_target_words(60, "en", seed)
        assert long[: len(short)] == short


def test_the_pool_is_lexicon_words_of_shared_letters_with_contiguous_lengths() -> None:
    pool = target_word_pool("en")
    letters = set(shared_letters("en"))
    assert pool and all(set(w) <= letters for w in pool)
    assert set("".join(pool)) == letters and min(map(len, pool)) >= MIN_TARGET_WORD
    assert set(pool) <= set(lexicon("en")) and list(pool) == sorted(pool)
    lengths = sorted({len(w) for w in pool})
    assert lengths == list(range(lengths[0], lengths[-1] + 1))  # any remainder >= min is fillable
    assert constants()["pool_size"] == {"en": len(pool)}


def test_the_prompt_names_the_words_and_spells_the_letters() -> None:
    instance = mint_positions("acrostic", 40, "en", 1)
    prompt = render_prompt(instance)
    words = draw_target_words(40, "en", 1)
    assert " ".join(words) in prompt
    assert show_spelled(str(instance.params["target"])) in prompt


def test_an_instance_whose_target_is_not_the_drawn_words_is_refused() -> None:
    instance = mint_positions("acrostic", 40, "en", 1)
    edited = instance.model_copy(update={"params": {**instance.params, "target": "abc"}})
    with pytest.raises(ValueError):
        render_prompt(edited)


@pytest.mark.parametrize("kind", KINDS)
def test_a_shorter_rungs_target_and_witness_are_the_longers_prefix(kind: str) -> None:
    """Paired rungs: the length is not in the generator's key."""
    for seed in range(10):
        short, long = (mint_positions(kind, w, "en", seed) for w in LENGTHS)
        assert long.params["target"].startswith(short.params["target"])
        assert witness_words(long)[: LENGTHS[0]] == witness_words(short)


def test_the_draw_varies_across_seeds() -> None:
    for kind in KINDS:
        targets = {mint_positions(kind, 60, "en", s).params["target"] for s in range(20)}
        assert len(targets) == 20, kind
    assert mint_positions("acrostic", 40, "en", 3) == mint_positions("acrostic", 40, "en", 3)


def test_the_suite_has_its_own_generator() -> None:
    assert "positions" not in all_procedures()
    keys = {positions_key(1, "en"), *(witness_key(1, kind, "en") for kind in KINDS)}
    assert len(keys) == 3 and not keys & {rng_key(pid, "en", 1) for pid in all_procedures()}


def test_no_eligible_letter_is_a_clean_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(positions_module, "MIN_WORDS", 10**6)
    with pytest.raises(NoPositionsDraw):
        mint_positions("telestich", 40, "en", 1)


@pytest.mark.parametrize(("kind", "length"), [("double_acrostic", 40), ("acrostic", 50)])
def test_a_kind_or_length_off_the_suite_is_refused(kind: str, length: int) -> None:
    with pytest.raises(ValueError):
        mint_positions(kind, length, "en", 1)


# --- the witness -----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("length", LENGTHS)
def test_every_witness_is_one_lexicon_word_per_letter_and_passes(kind: str, length: int) -> None:
    words = set(lexicon("en"))
    for seed in PROOF_SEEDS:
        instance = mint_positions(kind, length, "en", seed)
        chosen = witness_words(instance)
        assert len(chosen) == length and set(chosen) <= words
        target = instance.params["target"]
        assert "".join(w[POSITION[kind]] for w in chosen) == target
        assert check(kind, witness(instance), lang="en", **instance.params).satisfied


def test_the_witness_is_seeded_by_the_instance() -> None:
    texts = {witness(mint_positions("telestich", 40, "en", seed)) for seed in range(10)}
    assert len(texts) == 10


def test_a_witness_failure_at_minting_is_an_error_never_a_redraw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def wrong(instance: Instance) -> str:
        calls.append(str(instance.params["target"]))
        return "cat " * 40

    monkeypatch.setattr(positions_module, "witness", wrong)
    with pytest.raises(PositionsMismatch):
        mint_positions("acrostic", 40, "en", 1)
    assert len(calls) == 1, "one proof attempt, no redraw"


@pytest.mark.parametrize("kind", KINDS)
def test_a_misplaced_answer_has_its_words_and_one_wrong_letter(kind: str) -> None:
    for seed in range(10):
        instance = mint_positions(kind, 40, "en", seed)
        report = check(kind, misplaced(instance), lang="en", **instance.params)
        assert [v.rule for v in report.violations] == [WRONG_LETTER]
        assert report.metrics["units"] == 40


# --- the instance and the prompt -------------------------------------------------------------


def test_a_positions_instance_serialises_with_its_suite_and_no_rung() -> None:
    instance = mint_positions("telestich", 60, "en", 1)
    data = json.loads(instance.model_dump_json())
    assert (data["suite"], data["word_floor"], data["params"]["unit"]) == ("positions", None, UNIT)
    assert "words" not in data
    assert Instance.model_validate_json(instance.model_dump_json()) == instance


@pytest.mark.parametrize(
    "change",
    [
        {"procedure_id": "double_acrostic"},
        {"params": {"target": "abc"}},
        {"params": {"target": "abc", "unit": "line"}},
        {"params": {"target": "ab c", "unit": "word"}},
        {"params": {"target": "ABC", "unit": "word"}},
        {"params": {"target": "", "unit": "word"}},
        {"params": {"target": 3, "unit": "word"}},
        {"params": {"target": "abc", "unit": "word", "fold_diacritics": False}},
        {"words": 40},
        {"origin": "fixture", "seed": None},
        {"level": "hard", "word_floor": 300},
    ],
)
def test_a_positions_instance_is_a_word_telestich_or_acrostic_at_easy(
    change: dict[str, Any],
) -> None:
    good = mint_positions("acrostic", 40, "en", 1).model_dump()
    Instance.model_validate(good)
    with pytest.raises(ValueError):
        Instance.model_validate({**good, **change})


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("length", LENGTHS)
def test_the_prompt_is_the_task_then_the_fence_instruction(kind: str, length: int) -> None:
    instance = mint_positions(kind, length, "en", 3)
    words = " ".join(draw_target_words(length, "en", 3))
    stated = {"words": length, "target_words": words}
    task = render_hint(kind, "en", instance.params, suite="positions", stated=stated)
    assert render_prompt(instance) == f"{task}\n\n{_FENCE_INSTRUCTION['en']}"
    target = instance.params["target"]
    assert f"exactly {length} words" in task and "one word per letter" in task
    assert task.endswith(f"The letters spell these words: {words}\nLetters: {' '.join(target)}")
    assert ("first letters" in task) == (kind == "acrostic")
    assert ("last letters" in task) == (kind == "telestich")


def test_the_two_kinds_templates_differ_only_in_the_letter_they_name() -> None:
    acrostic, telestich = (positions_templates("en")[k] for k in ("acrostic", "telestich"))
    swapped = acrostic.replace("first letters", "last letters").replace("begins", "ends")
    assert swapped == telestich


def test_the_shown_target_is_the_target_the_checker_reads() -> None:
    """Ruling R127: the letters are spaced apart; the checker's target ignores what is not a
    letter, so the prompt's letters, read as a target, are the instance's."""
    instance = mint_positions("telestich", 40, "en", 2)
    shown = show_spelled(instance.params["target"])
    text = witness(instance)
    assert check("telestich", text, lang="en", target=shown, unit=UNIT).satisfied
    assert shown.replace(" ", "") == instance.params["target"]


def test_the_constraints_prompts_of_the_same_rows_are_unchanged() -> None:
    pool = {row.procedure_id for row in mintable_pool("en")[0]}
    for kind in KINDS:
        assert kind in pool
        instance = mint(kind, "en", 1)
        assert instance.suite is None and "Letters:" not in render_prompt(instance)


def test_the_pinned_constants_cover_the_lexicon(monkeypatch: pytest.MonkeyPatch) -> None:
    before = constants()
    monkeypatch.setattr(positions_module, "lexicon", lambda lang: lexicon(lang)[1:])
    assert constants() != before


def _positions_digest() -> str:
    path = positions_template_path("en")
    pinned = json.dumps(constants(), sort_keys=True)
    return hashlib.sha256(path.read_bytes() + b"\0" + pinned.encode()).hexdigest()


def test_positions_text_and_draws_are_pinned_to_their_version() -> None:
    """The version covers the template file, the drawing constants and the target's
    rendering; the draw and witness code are covered by the snapshot below."""
    assert (POSITIONS_TEMPLATE_VERSION, show_spelled("abc"), _positions_digest()) == (
        "3",
        "a b c",
        "d49568398f67fee09c706c1bb1f75e59e1a06769fe3c7e0b1ff83078be64e955",
    ), "positions text or draws changed: bump POSITIONS_TEMPLATE_VERSION and update this pin"


#: Every kind and length, seeds `SNAPSHOT_SEEDS`: each instance's JSON, its prompt and its
#: witness's hash, with the pinned digest, written at the version it records, with an
#: append-only history. Regenerate after a deliberate change, with the version bumped first:
#: `uv run python -c "import test_positions as t; t.write_snapshot()"` from `tests/`.
SNAPSHOT = Path(__file__).parent / "data" / "positions-snapshot.json"
SNAPSHOT_SEEDS = (1, 2)


def _snapshot_versions() -> dict[str, str]:
    return {"positions_template_version": POSITIONS_TEMPLATE_VERSION}


def _snapshot() -> dict[str, Any]:
    entries = [
        {
            "instance": json.loads(i.model_dump_json()),
            "prompt": render_prompt(i),
            "witness_sha256": hashlib.sha256(witness(i).encode()).hexdigest(),
        }
        for kind in KINDS
        for length in LENGTHS
        for seed in SNAPSHOT_SEEDS
        for i in [mint_positions(kind, length, "en", seed)]
    ]
    return {"text": {"templates_and_constants": _positions_digest()}, "entries": entries}


def write_snapshot() -> None:
    versioned_snapshot.write(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_positions_instances_and_prompts_match_their_snapshot() -> None:
    versioned_snapshot.check(SNAPSHOT, _snapshot_versions(), _snapshot())


# --- the run ---------------------------------------------------------------------------------

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 3, tzinfo=UTC)


def _plan(n: int = 1, seed: int = 1) -> list[Instance]:
    plan = plan_instances(
        positions_rows("en")[0], lang="en", seed=seed, n=n, origin="minted", suite="positions"
    )
    assert all(isinstance(i, Instance) for i in plan)
    return list(plan)


def _run(
    fake: Callable[[list[Instance]], FakeModel],
    *,
    n: int = 1,
    repair_rounds: int = 0,
    limit: int | None = None,
) -> RunResult:
    plan = _plan(n)
    return run(
        positions_rows("en")[0], fake(plan[:limit] if limit else plan), PARAMS, lang="en",
        seed=1, n=n, origin="minted", limit=limit, excluded=[], clock=lambda: CLOCK,
        repair_rounds=repair_rounds, suite="positions",
    )  # fmt: skip


def _answering(texts: Callable[[Instance], str]) -> Callable[[list[Instance]], FakeModel]:
    def build(plan: list[Instance]) -> FakeModel:
        responses = {render_prompt(t): f"```\n{texts(t)}\n```" for t in plan}
        return FakeModel(lambda p: responses[p], id="answering")

    return build


def test_the_suite_has_its_two_kinds_proven_by_construction() -> None:
    rows, excluded = positions_rows("en")
    assert [r.procedure_id for r in rows] == list(KINDS) and excluded == []
    assert not any(r.external_proof for r in rows)
    rows, excluded = positions_rows("fr")
    assert rows == [] and sorted(e.procedure_id for e in excluded) == sorted(KINDS)


def test_the_plan_is_seed_major_with_each_pair_adjacent() -> None:
    """Ruling R133: per instance seed, per length, both kinds side by side."""
    plan = _plan(n=2, seed=7)
    expected = [
        mint_positions(kind, length, "en", instance_seed(7, k))
        for k in range(2)
        for length in LENGTHS
        for kind in KINDS
    ]
    assert plan == expected


@pytest.mark.parametrize("change", [{"level": "medium"}, {"compose": 2}, {"origin": "fixture"}])
def test_positions_are_minted_easy_and_not_composed(change: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {"lang": "en", "seed": 1, "n": 1, "origin": "minted"}
    with pytest.raises(ValueError, match="positions"):
        plan_instances(positions_rows("en")[0], **{**kwargs, **change}, suite="positions")


def test_the_positions_plan_refuses_another_row() -> None:
    with pytest.raises(ValueError, match="kinds"):
        plan_instances(lipogram_rows("en")[0], lang="en", seed=1, n=1, origin="minted",
                       suite="positions")  # fmt: skip


def test_the_witness_fake_passes_everything_in_every_slice() -> None:
    result = _run(witness_fake, n=2)
    agg = result.aggregates
    total = 2 * len(KINDS) * len(LENGTHS)
    assert (agg.instances, agg.pass_at_1, agg.pass_at_1_strict) == (total, 1.0, 1.0)
    assert agg.pass_at_1_low is not None and agg.pass_at_1_high == 1.0
    parts = agg.positions
    assert parts is not None
    assert list(parts.by_kind) == list(KINDS)
    assert list(parts.by_target_length) == [str(w) for w in LENGTHS]
    assert list(parts.by_kind_and_length) == [f"{k}:{w}" for k in KINDS for w in LENGTHS]
    for cell in [*parts.by_kind.values(), *parts.by_target_length.values()]:
        assert (cell.scored, cell.pass_at_1, cell.pass_at_1_high) == (4, 1.0, 1.0)
    gap = parts.paired_gap
    assert (gap.pairs, gap.pass_at_1_gap, gap.score_at_1_gap) == (4, 0.0, 0.0)
    for record in result.records:
        assert record.length is None and (record.row_shape, record.level_proof) == ("shaped", None)
    assert set(agg.by_proof) == {"constructed"} and agg.by_level_proof == {}


def test_the_misplaced_fake_fails_everything_on_one_letter() -> None:
    agg = _run(misplaced_fake, n=2).aggregates
    total = 2 * len(KINDS) * len(LENGTHS)
    assert agg.pass_at_1 == 0.0 and agg.scored == total
    assert agg.violation_rules == {WRONG_LETTER: total}
    assert agg.failure_classes == {failure_class(WRONG_LETTER): total}
    assert agg.positions is not None
    assert agg.positions.by_target_length["40"].score_at_1 == pytest.approx(39 / 40)
    assert agg.positions.by_target_length["60"].score_at_1 == pytest.approx(59 / 60)


def test_the_paired_gap_is_acrostic_minus_telestich_over_pairs() -> None:
    """Acrostics answered with their witness, telestichs misplaced: every pair is discordant
    for the acrostic, so the gap is 1 and the score gap the telestich's lost letter."""

    def text(t: Instance) -> str:
        return witness(t) if t.procedure_id == "acrostic" else misplaced(t)

    parts = _run(_answering(text), n=2).aggregates.positions
    assert parts is not None
    gap = parts.paired_gap
    assert (gap.pairs, gap.acrostic_pass_at_1, gap.telestich_pass_at_1) == (4, 1.0, 0.0)
    assert (gap.pass_at_1_gap, gap.only_acrostic_passed, gap.only_telestich_passed) == (1, 4, 0)
    assert gap.mcnemar_p == mcnemar_exact_p(4, 0) == 0.125
    assert gap.score_at_1_gap == pytest.approx((1 / 40 + 1 / 60) / 2)
    assert parts.paired_gap_by_length["40"].score_at_1_gap == pytest.approx(1 / 40)
    assert parts.by_kind["acrostic"].pass_at_1 == 1.0
    assert parts.by_kind["telestich"].pass_at_1 == 0.0


@pytest.mark.parametrize("limit", [2, 4, 6])
def test_a_limited_run_keeps_whole_pairs_and_its_gap(limit: int) -> None:
    """Ruling R133: every seed and length a limit keeps has both kinds, so the gap is
    defined over all of them."""
    result = _run(witness_fake, n=2, limit=limit)
    kept: dict[tuple[int | None, int], set[str]] = {}
    for record in result.records:
        assert isinstance(record.instance, Instance)
        key = (record.instance.seed, len(record.instance.params["target"]))
        kept.setdefault(key, set()).add(record.instance.procedure_id)
    assert all(kinds == set(KINDS) for kinds in kept.values()), kept
    parts = result.aggregates.positions
    assert parts is not None and parts.paired_gap.pairs == limit // 2
    assert parts.paired_gap.pass_at_1_gap == 0.0


def test_an_odd_limit_is_refused() -> None:
    with pytest.raises(ValueError, match="pairs"):
        _run(witness_fake, n=2, limit=3)


def test_an_unscored_answer_leaves_its_pair_out() -> None:
    result = _run(witness_fake, n=2)
    unscored = [
        r.model_copy(update={"report": None, "extraction": None, "completion": None, "error": "x"})
        if isinstance(r.instance, Instance) and r.instance.procedure_id == "acrostic" and i % 4 == 1
        else r
        for i, r in enumerate(result.records)
    ]
    assert PairedGap.from_records(unscored).pairs == 2


def test_a_positions_repair_is_the_constraints_feedback() -> None:
    """Ruling R129: repair as the other single-turn suites; the feedback names the word's
    wrong letter and the target's letter there, which the prompt already shows."""
    result = _run(misplaced_fake, repair_rounds=1)
    assert result.manifest.feedback_template_version == FEEDBACK_TEMPLATE_VERSION
    for record in result.records:
        (repair,) = record.repairs
        assert record.report is not None and isinstance(record.instance, Instance)
        assert repair.prompt == render_feedback(record.report, "en", None)
        first = record.instance.params["target"][0]
        assert WRONG_LETTER in repair.prompt and f'expected "{first}"' in repair.prompt
    assert result.aggregates.repair_at_k == [0.0, 0.0]


# --- the manifest and the result -------------------------------------------------------------


def test_a_positions_run_records_its_suite_version_and_constants() -> None:
    result = _run(witness_fake)
    m = result.manifest
    assert (m.suite, m.positions_template_version) == ("positions", POSITIONS_TEMPLATE_VERSION)
    assert m.positions_constants == constants()
    assert (m.word_floor, m.letter_frequencies_version, m.ladder) == (None, None, None)
    assert m.word_source == positions_module.word_source("en")
    assert RunResult.model_validate_json(result.model_dump_json()) == result


_POSITIONS_MANIFEST = ("positions_template_version", "positions_constants")


def test_other_suites_results_gain_no_positions_keys() -> None:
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
    for result in (constraints, transforms):
        data = json.loads(result.model_dump_json())
        assert not set(_POSITIONS_MANIFEST) & set(data["manifest"])
        assert "positions" not in data["aggregates"]
        assert not {"pass_at_1_low", "pass_at_1_high"} & set(data["aggregates"])
    positions = json.loads(_run(witness_fake).model_dump_json())
    assert set(_POSITIONS_MANIFEST) <= set(positions["manifest"])
    assert {"positions", "pass_at_1_low", "pass_at_1_high"} <= set(positions["aggregates"])
    others = {"by_size", "letter_avoidance", "by_words", "chronogram", "vigilance", "turns"}
    assert not others & set(positions["aggregates"])


@pytest.mark.parametrize(
    "change",
    [
        {"suite": None},
        {"positions_template_version": None},
        {"positions_constants": None},
        {"positions_constants": {"kinds": list(KINDS)}},
        {"suite": "chronogram"},
        {"level": "hard"},
        {"word_floor": 40},
        {"compose": 2, "composition_version": "x", "composite_template_version": "1"},
    ],
)  # fmt: skip
def test_a_manifest_refuses_an_inconsistent_positions_suite(change: dict[str, Any]) -> None:
    manifest = _run(witness_fake).manifest.model_dump()
    Manifest.model_validate(manifest)
    with pytest.raises(ValueError):
        Manifest.model_validate({**manifest, **change})


def test_a_constraints_manifest_refuses_positions_fields() -> None:
    manifest = _run(witness_fake).manifest.model_dump()
    clean = {k: v for k, v in manifest.items() if k not in ("suite", *_POSITIONS_MANIFEST)}
    Manifest.model_validate(clean)
    for name in _POSITIONS_MANIFEST:
        with pytest.raises(ValueError, match="go together"):
            Manifest.model_validate({**clean, name: manifest[name]})


def test_a_result_refuses_records_off_its_kinds_lengths_or_unit() -> None:
    data = json.loads(_run(witness_fake).model_dump_json())
    RunResult.model_validate(data)
    record = data["records"][0]
    short = {**record["instance"]["params"], "target": record["instance"]["params"]["target"][:39]}
    stray = {**record, "instance": {**record["instance"], "params": short}}
    with pytest.raises(ValueError, match="letters"):
        RunResult.model_validate({**data, "records": [stray]})
    constants_ = {**data["manifest"]["positions_constants"], "kinds": ["acrostic"]}
    narrowed = {**data["manifest"], "positions_constants": constants_}
    with pytest.raises(ValueError, match="kind"):
        RunResult.model_validate({**data, "manifest": narrowed, "records": [record]})
    constants_ = {**data["manifest"]["positions_constants"], "unit": "line"}
    with pytest.raises(ValueError, match="unit"):
        RunResult.model_validate(
            {**data, "manifest": {**data["manifest"], "positions_constants": constants_}}
        )
    length = {"words": 40, "floor": 40, "met": True}
    with pytest.raises(ValueError, match="no floor"):
        RunResult.model_validate({**data, "records": [{**record, "length": length}]})
    bare = {k: v for k, v in data["manifest"].items() if k not in ("suite", *_POSITIONS_MANIFEST)}
    with pytest.raises(ValueError, match="suite"):
        RunResult.model_validate({**data, "manifest": bare})


# --- the CLI ---------------------------------------------------------------------------------


def test_a_fake_positions_run_passes_and_says_so(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "positions", "--n", "2"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "suite=positions unit=word kinds=telestich,acrostic target lengths=40,60" in (
        result.output
    )
    assert "pass@1=1.000" in result.output and "extraction failure rate=0.000" in result.output
    for kind in KINDS:
        for length in LENGTHS:
            assert f"{kind} {length} letters: scored=2 pass@1=1.000" in result.output
        assert f"kind {kind}: scored=4 pass@1=1.000" in result.output
    assert "paired gap (acrostic minus telestich): pairs=4" in result.output
    assert "failure classes: none" in result.output
    assert "pass@1 by shape" not in result.output and "level proof" not in result.output
    loaded = RunResult.load(out)
    assert loaded.manifest.suite == "positions" and len(loaded.records) == 8


def test_the_positions_summary_prints_the_gap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli_module._summary(_run(misplaced_fake), tmp_path / "result.json")
    out = capsys.readouterr().out
    assert "gap=+0.000" in out and "only acrostic passed=0 only telestich passed=0" in out
    assert f"failure classes: {failure_class(WRONG_LETTER)}=4" in out


@pytest.mark.parametrize(
    ("extra", "hint"),
    [
        (["--compose", "2"], "--compose"),
        (["--fixture-params"], "--fixture-params"),
        (["--level", "medium"], "--level"),
        (["--ladder", "length"], "--ladder"),
    ],
)
def test_positions_with_compose_fixtures_a_level_or_a_ladder_is_a_usage_error(
    tmp_path: Path, extra: list[str], hint: str
) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "positions", *extra, "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and hint in result.output and not out.exists()


def test_a_failed_draw_at_plan_time_is_a_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(positions_module, "MIN_WORDS", 10**6)
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "positions", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and isinstance(result.exception, SystemExit)
    output = " ".join(result.output.split())
    assert "error: cannot plan --suite positions" in output and "nothing written" in output
    assert not out.exists() and not out.with_name(out.name + ".jsonl").exists()


def test_an_odd_limit_is_a_usage_error(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "positions", "--limit", "3"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 2 and "--limit" in result.output and not out.exists()
