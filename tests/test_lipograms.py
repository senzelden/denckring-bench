"""The lipogram suite (spec D10): the draw, minting, the witness proof, the prompt and its
snapshot. The template's D6 guards are in `test_templates.py`. No network."""

import hashlib
import json
import random
import re
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import versioned_snapshot
from denckring import InvalidParams, Lang, all_procedures, check
from typer.testing import CliRunner

import denckring_bench.cli as cli_module
from denckring_bench import lipograms as lipograms_module
from denckring_bench.cli import app
from denckring_bench.fakes import (
    apply_fake,
    golden_fake,
    stray_letter,
    stray_letter_fake,
    witness_fake,
)
from denckring_bench.levels import BELOW_WORD_FLOOR, count_words
from denckring_bench.lipograms import (
    FORBIDDEN_LETTER,
    LETTERS,
    LIPOGRAM_WORDS,
    MAX_ATTEMPTS,
    MIN_WORDS_LEFT,
    PROCEDURE_ID,
    SIZES,
    LipogramMismatch,
    NoLipogramDraw,
    drawing_constants,
    free_words,
    letters_for,
    lipogram_key,
    lipogram_rows,
    mint_lipogram,
    witness,
    words_left,
)
from denckring_bench.manifest import Manifest, RunResult
from denckring_bench.mint import (
    Instance,
    lexicon,
    mint,
    mintable_pool,
    rng_key,
    words_between,
)
from denckring_bench.mint import word_source as mint_word_source
from denckring_bench.models import FakeModel, SamplingParams
from denckring_bench.prompts import (
    _FENCE_INSTRUCTION,
    _WORD_FLOOR,
    FEEDBACK_TEMPLATE_VERSION,
    LIPOGRAM_TEMPLATE_VERSION,
    render_feedback,
    render_prompt,
)
from denckring_bench.run import instance_seed, plan_instances, run
from denckring_bench.taxonomy import failure_class
from denckring_bench.templates import (
    UnsetTemplateParameter,
    data_dir,
    lipogram_templates,
    render_hint,
    show_letters,
)
from denckring_bench.transforms import TRANSFORM_ROWS, transform_rows

#: Seeds per size the proof and the draw tests run over (the brief's 60).
PROOF_SEEDS = range(60)


def test_the_constants_are_spec_d10s() -> None:
    assert (SIZES, LETTERS, MIN_WORDS_LEFT, LIPOGRAM_WORDS, MAX_ATTEMPTS) == (
        (1, 2, 3, 4),
        "etaoinshr",
        250,
        150,
        100,
    )
    assert PROCEDURE_ID == "consonantal_lipogram"


# --- the lexicon -----------------------------------------------------------------------------


def test_words_left_counts_the_mint_lexicon_words_free_of_every_letter() -> None:
    """The lexicon is the one `mint` draws targets from, not a second derivation."""
    for letters in ("e", "ts", "eist", "niae"):
        free = [w for w in lexicon("en") if not any(c in w for c in letters)]
        assert list(free_words(letters, "en")) == free
        assert words_left(letters, "en") == len(free)
    assert words_left("", "en") == len(lexicon("en"))


# --- the draw --------------------------------------------------------------------------------


@pytest.mark.parametrize("size", SIZES)
def test_every_draw_is_distinct_common_letters_that_meet_the_floor(size: int) -> None:
    for seed in PROOF_SEEDS:
        forbidden = mint_lipogram(size, "en", seed).params["forbidden"]
        assert len(forbidden) == size and len(set(forbidden)) == size, "no repeated letter"
        assert set(forbidden) <= set(LETTERS)
        assert words_left(forbidden, "en") >= MIN_WORDS_LEFT, (size, seed, forbidden)


@pytest.mark.parametrize("size", SIZES)
def test_minting_is_deterministic_per_seed_and_varies_across_seeds(size: int) -> None:
    assert mint_lipogram(size, "en", 7) == mint_lipogram(size, "en", 7)
    draws = {mint_lipogram(size, "en", seed).params["forbidden"] for seed in range(20)}
    assert len(draws) > 1


def test_letters_keep_their_draw_order() -> None:
    """`forbidden` is the letters in draw order, not sorted: the first unrejected sample."""
    for size in SIZES:
        for seed in range(10):
            rng = random.Random(lipogram_key(seed, size, "en"))
            while True:
                letters = "".join(rng.sample(LETTERS, size))
                if words_left(letters, "en") >= MIN_WORDS_LEFT:
                    break
            assert mint_lipogram(size, "en", seed).params["forbidden"] == letters


def test_the_suite_has_its_own_generator() -> None:
    """No row is named `lipograms`, so the key never equals a constraints or transform row's,
    and each size has its own."""
    assert "lipograms" not in all_procedures()
    keys = {lipogram_key(1, size, "en") for size in SIZES}
    assert len(keys) == len(SIZES)
    assert not keys & {rng_key(pid, "en", 1) for pid in all_procedures()}


def test_a_set_below_the_floor_is_redrawn_not_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def few_at_first(letters: str, lang: Any) -> int:
        calls.append(letters)
        return 0 if len(calls) <= 3 else MIN_WORDS_LEFT

    monkeypatch.setattr(lipograms_module, "words_left", few_at_first)
    instance = mint_lipogram(2, "en", 5)
    rng = random.Random(lipogram_key(5, 2, "en"))
    samples = ["".join(rng.sample(LETTERS, 2)) for _ in range(4)]
    assert calls == samples, "redrawn from the same generator"
    assert instance.params["forbidden"] == samples[3]


def test_exhausting_the_attempts_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def none_left(letters: str, lang: Any) -> int:
        calls.append(letters)
        return MIN_WORDS_LEFT - 1

    monkeypatch.setattr(lipograms_module, "words_left", none_left)
    with pytest.raises(NoLipogramDraw):
        mint_lipogram(4, "en", 1)
    assert len(calls) == MAX_ATTEMPTS


@pytest.mark.parametrize("size", [0, 5])
def test_a_size_off_the_ladder_is_refused(size: int) -> None:
    with pytest.raises(ValueError):
        mint_lipogram(size, "en", 1)


# --- the proof -------------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "de"])
@pytest.mark.parametrize("size", SIZES)
def test_every_witness_passes_the_checker_and_the_floor(size: int, lang: Lang) -> None:
    for seed in PROOF_SEEDS:
        instance = mint_lipogram(size, lang, seed)
        text = witness(instance)
        assert check(PROCEDURE_ID, text, lang=lang, **instance.params).satisfied, (size, seed)
        assert count_words(text, lang) >= LIPOGRAM_WORDS, (size, seed)
        assert set(text.split()) <= set(free_words(instance.params["forbidden"], lang))


def test_the_witness_is_seeded_by_the_instance() -> None:
    assert witness(mint_lipogram(2, "en", 1)) == witness(mint_lipogram(2, "en", 1))
    by_letter: dict[str, Instance] = {}
    for seed in range(40):
        instance = mint_lipogram(1, "en", seed)
        first = by_letter.setdefault(instance.params["forbidden"], instance)
        if first is not instance:
            assert witness(first) != witness(instance), "same letters, another seed's order"
            return
    pytest.fail("no two seeds drew the same letter")


def test_a_witness_failure_at_minting_is_an_error_never_a_redraw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def wrong(instance: Instance) -> str:
        forbidden = str(instance.params["forbidden"])
        calls.append(forbidden)
        return " ".join([forbidden] * LIPOGRAM_WORDS)  # every letter forbidden

    monkeypatch.setattr(lipograms_module, "witness", wrong)
    with pytest.raises(LipogramMismatch):
        mint_lipogram(2, "en", 1)
    assert len(calls) == 1, "one proof attempt, no redraw"


def test_a_short_witness_fails_the_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lipograms_module, "count_words", lambda text, lang: LIPOGRAM_WORDS - 1)
    with pytest.raises(LipogramMismatch):
        lipograms_module.prove(mint_lipogram(1, "en", 1))


# --- the instance ----------------------------------------------------------------------------


def test_a_lipogram_instance_serialises_with_its_suite() -> None:
    instance = mint_lipogram(3, "en", 1)
    data = json.loads(instance.model_dump_json())
    assert (data["suite"], data["level"], data["word_floor"]) == ("lipograms", "easy", None)
    assert Instance.model_validate_json(instance.model_dump_json()) == instance
    assert "suite" not in json.loads(mint("lipogram", "en", 1).model_dump_json())


@pytest.mark.parametrize(
    "change",
    [
        {"params": {}},
        {"params": {"forbidden": 3}},
        {"params": {"forbidden": "e", "fold_diacritics": False}},
        {"origin": "fixture", "seed": None},
        {"level": "hard", "word_floor": 300},
        {"level": "medium"},
    ],
)
def test_a_lipogram_instance_is_minted_at_easy_with_letters_and_no_floor(
    change: dict[str, Any],
) -> None:
    good = mint_lipogram(2, "en", 1).model_dump()
    Instance.model_validate(good)
    with pytest.raises(ValueError):
        Instance.model_validate({**good, **change})


# --- the prompt ------------------------------------------------------------------------------


@pytest.mark.parametrize("size", SIZES)
def test_the_prompt_quotes_every_letter_and_never_the_raw_string(size: int) -> None:
    for seed in range(10):
        instance = mint_lipogram(size, "en", seed)
        forbidden = instance.params["forbidden"]
        prompt = render_prompt(instance)
        for letter in forbidden:
            assert f'"{letter}"' in prompt
        template = lipogram_templates("en")[PROCEDURE_ID]
        task = template.format(words=LIPOGRAM_WORDS, forbidden=show_letters(forbidden))
        assert prompt.startswith(task + "\n\n"), "the letters render quoted, one by one"
        if size > 1:
            assert f'"{forbidden}"' not in prompt and f" {forbidden} " not in prompt


def test_show_letters_names_one_letter_or_any_of_several_each_quoted() -> None:
    """Ruling R77: a one-letter prompt reads naturally."""
    assert show_letters("r") == 'the letter "r"'
    assert show_letters("et") == 'any of the letters "e", "t"'


def test_a_one_letter_prompt_names_the_letter() -> None:
    instance = mint_lipogram(1, "en", 1)
    assert f'never uses the letter "{instance.params["forbidden"]}",' in render_prompt(instance)
    assert "any of the letters" not in render_prompt(instance)


def test_the_pinned_constants_cover_the_lexicon(monkeypatch: pytest.MonkeyPatch) -> None:
    """A change in the upstream word data changes the pinned constants, so the pin and the
    snapshot cue a version bump."""
    before = drawing_constants()
    monkeypatch.setattr(lipograms_module, "lexicon", lambda lang: lexicon(lang)[1:])
    assert drawing_constants() != before


def test_the_prompt_is_the_task_with_the_suites_floor_then_the_fence_instruction() -> None:
    instance = mint_lipogram(2, "en", 3)
    task = render_hint(
        PROCEDURE_ID, "en", instance.params, suite="lipograms", stated={"words": LIPOGRAM_WORDS}
    )
    assert render_prompt(instance) == f"{task}\n\n{_FENCE_INSTRUCTION['en']}"
    assert f"at least {LIPOGRAM_WORDS} words" in task
    # Ruling R82: the floor's counting rule, worded as the levels floor line words it.
    (rule,) = re.findall(r"\(.*\)", _WORD_FLOOR["en"])
    assert f"at least {LIPOGRAM_WORDS} words {rule}" in task
    assert task.count(str(LIPOGRAM_WORDS)) == 1, "no separate levels floor line"


def test_the_suites_floor_is_stated_not_a_parameter() -> None:
    with pytest.raises(UnsetTemplateParameter) as raised:
        render_hint(PROCEDURE_ID, "en", {"forbidden": "et"}, suite="lipograms")
    assert raised.value.param == "words"
    with pytest.raises(ValueError):
        render_hint(PROCEDURE_ID, "en", {"forbidden": "et"}, stated={"words": 150})
    with pytest.raises(InvalidParams):
        render_hint(PROCEDURE_ID, "en", {"forbidden": "et", "words": 150}, suite="lipograms")


def test_the_constraints_prompt_of_the_same_row_is_unchanged() -> None:
    """The pool's consonantal lipogram keeps the constraints hint and its raw rendering."""
    assert PROCEDURE_ID in {row.procedure_id for row in mintable_pool("en")[0]}
    instance = mint(PROCEDURE_ID, "en", 1)
    assert instance.suite is None
    assert f'"{instance.params["forbidden"]}"' in render_prompt(instance)


def _lipogram_digest() -> str:
    path = data_dir().joinpath("lipograms.en.toml")
    constants = json.dumps(drawing_constants(), sort_keys=True)
    return hashlib.sha256(path.read_bytes() + b"\0" + constants.encode()).hexdigest()


def test_lipogram_text_and_draws_are_pinned_to_their_version() -> None:
    """The version covers the template file, the drawing constants and the letters' rendering:
    a change forces a bump. The drawing code is covered by the snapshot below."""
    assert (
        LIPOGRAM_TEMPLATE_VERSION,
        show_letters("r"),
        show_letters("ab"),
        _lipogram_digest(),
    ) == (
        "3",
        'the letter "r"',
        'any of the letters "a", "b"',
        "7a5d3912b103fb0a18664efd68ebfe41da0497fd13de9ff4a17c6fc6830622b8",
    ), "lipogram text or draws changed: bump LIPOGRAM_TEMPLATE_VERSION and update this pin"


#: Every size, seeds `SNAPSHOT_SEEDS`: each instance's JSON and its prompt, with the digest the
#: pin above covers, as written at the version it records, with an append-only history of each
#: version's content digest. Regenerate after a deliberate change, with the version bumped first
#: (`write_snapshot` refuses new content under a recorded version):
#: `uv run python -c "import test_lipograms as t; t.write_snapshot()"` from `tests/`.
SNAPSHOT = Path(__file__).parent / "data" / "lipogram-snapshot.json"
SNAPSHOT_SEEDS = (1, 2)


def _snapshot_versions() -> dict[str, str]:
    return {"lipogram_template_version": LIPOGRAM_TEMPLATE_VERSION}


def _snapshot() -> dict[str, Any]:
    entries = [
        {"instance": json.loads(i.model_dump_json()), "prompt": render_prompt(i)}
        for size in SIZES
        for seed in SNAPSHOT_SEEDS
        for i in [mint_lipogram(size, "en", seed)]
    ]
    return {"text": {"templates_and_constants": _lipogram_digest()}, "entries": entries}


def write_snapshot() -> None:
    versioned_snapshot.write(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_lipogram_instances_and_prompts_match_their_snapshot() -> None:
    """Any change to the draw, the prompt or the pinned text fails here until
    LIPOGRAM_TEMPLATE_VERSION is bumped and the snapshot rewritten with it."""
    versioned_snapshot.check(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_the_lipogram_template_is_the_suites_one_row() -> None:
    assert set(lipogram_templates("en")) == {PROCEDURE_ID}
    assert not set(lipogram_templates("en")) & set(TRANSFORM_ROWS)


# --- the run (L2) -----------------------------------------------------------------------------

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 2, tzinfo=UTC)


def _plan(n: int = 1, seed: int = 1) -> list[Instance]:
    plan = plan_instances(
        lipogram_rows("en")[0], lang="en", seed=seed, n=n, origin="minted", suite="lipograms"
    )
    assert all(isinstance(i, Instance) for i in plan)
    return list(plan)


def _run(
    fake: Any, *, n: int = 1, repair_rounds: int = 0, journal: Path | None = None
) -> RunResult:
    rows = lipogram_rows("en")[0]
    model: FakeModel = fake(_plan(n))
    return run(
        rows, model, PARAMS, lang="en", seed=1, n=n, origin="minted", limit=None, excluded=[],
        clock=lambda: CLOCK, repair_rounds=repair_rounds, suite="lipograms", journal=journal,
    )  # fmt: skip


def _answering(texts: Callable[[int, Instance], str]) -> Callable[[list[Instance]], FakeModel]:
    """A fake answering the i-th planned instance with `texts(i, instance)` in a fence."""

    def build(plan: list[Instance]) -> FakeModel:
        responses = {render_prompt(t): f"```\n{texts(i, t)}\n```" for i, t in enumerate(plan)}
        return FakeModel(lambda p: responses[p], id="answering")

    return build


def test_the_suite_has_one_row_proven_by_construction() -> None:
    rows, excluded = lipogram_rows("en")
    assert [r.procedure_id for r in rows] == [PROCEDURE_ID] and excluded == []
    assert not rows[0].external_proof, "the proof is the witness built at minting"
    # German has its own template (spec D18, R192); French has none.
    rows, excluded = lipogram_rows("de")
    assert [r.procedure_id for r in rows] == [PROCEDURE_ID] and excluded == []
    rows, excluded = lipogram_rows("fr")
    assert rows == [] and [e.procedure_id for e in excluded] == [PROCEDURE_ID]


def test_a_language_without_the_lipogram_template_is_excluded_with_its_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A language that offers the row but has no lipogram template is `no_prompt_hint`."""
    import denckring_bench.mint as mint_module
    import denckring_bench.templates as templates_module

    monkeypatch.setattr(templates_module, "lipogram_templates", lambda lang: {})
    mint_module.placeholder_schemas.cache_clear()  # a cached lookup would bypass the patch
    try:
        rows, excluded = lipogram_rows("de")
    finally:
        mint_module.placeholder_schemas.cache_clear()
    assert rows == [] and [e.procedure_id for e in excluded] == [PROCEDURE_ID]
    assert excluded[0].reason.startswith("no_prompt_hint"), excluded[0].reason


def test_the_plan_is_n_instances_per_size_from_the_instance_seeds() -> None:
    plan = _plan(n=3, seed=7)
    assert [len(i.params["forbidden"]) for i in plan] == [s for s in SIZES for _ in range(3)]
    assert [i.seed for i in plan] == [instance_seed(7, k) for _ in SIZES for k in range(3)]
    assert plan == [mint_lipogram(s, "en", instance_seed(7, k)) for s in SIZES for k in range(3)]
    assert all(i.suite == "lipograms" and i.word_floor is None for i in plan)


@pytest.mark.parametrize(
    "change",
    [{"level": "medium"}, {"compose": 2}, {"origin": "fixture"}],
)
def test_lipograms_are_minted_easy_and_not_composed(change: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {"lang": "en", "seed": 1, "n": 1, "origin": "minted"}
    with pytest.raises(ValueError, match="lipograms"):
        plan_instances(lipogram_rows("en")[0], **{**kwargs, **change}, suite="lipograms")


def test_the_lipogram_plan_refuses_another_row() -> None:
    with pytest.raises(ValueError, match="one row"):
        plan_instances(
            mintable_pool("en")[0][:2], lang="en", seed=1, n=1, origin="minted", suite="lipograms"
        )


def test_the_witness_fake_passes_every_instance_at_the_floor() -> None:
    result = _run(witness_fake, n=2)
    agg = result.aggregates
    assert (agg.instances, agg.pass_at_1, agg.score_at_1) == (2 * len(SIZES), 1, 1)
    assert agg.pass_at_1_strict == 1
    assert agg.by_size is not None and set(agg.by_size) == {str(s) for s in SIZES}
    assert all(b.instances == 2 and b.pass_at_1 == 1.0 for b in agg.by_size.values())
    assert agg.mean_forbidden_hits is None, "no failed answer"
    for record in result.records:
        assert record.length is not None and record.length.floor == LIPOGRAM_WORDS
        assert record.length.met
        assert (record.row_shape, record.level_proof) == ("open", None)
    assert set(agg.by_length) == {"met"} and agg.length_met_rate == 1.0
    # Ruling R83: easy, so no level proof; the witness is the existence proof (`by_proof`).
    assert agg.by_level_proof == {} and set(agg.by_proof) == {"constructed"}


def test_one_stray_letter_fails_an_answer_with_one_hit() -> None:
    result = _run(stray_letter_fake, n=2)
    agg = result.aggregates
    assert agg.pass_at_1 == 0.0 and agg.scored == 2 * len(SIZES)
    assert agg.mean_forbidden_hits == 1.0
    assert agg.violation_rules == {FORBIDDEN_LETTER: 2 * len(SIZES)}
    assert agg.failure_classes == {failure_class(FORBIDDEN_LETTER): 2 * len(SIZES)}
    for record in result.records:
        assert record.report is not None and record.length is not None and record.length.met
        assert [v.rule for v in record.report.violations] == [FORBIDDEN_LETTER]


def test_forbidden_letter_is_the_rule_the_installed_checker_emits() -> None:
    (instance,) = _plan()[:1]
    report = check(PROCEDURE_ID, stray_letter(instance), lang="en", **instance.params)
    assert [v.rule for v in report.violations] == [FORBIDDEN_LETTER]


#: Combining marks tried, in order, for a letter's accented form (the first that composes).
_MARKS = ("\u0301", "\u030c", "\u0302", "\u0308", "\u0327")


def _accented(letter: str) -> str:
    return next(f for m in _MARKS if len(f := unicodedata.normalize("NFC", letter + m)) == 1)


#: Each language's suite letters (spec D18: German draws its own nine).
_SUITE_LETTERS = [(lang, letter) for lang in ("en", "de") for letter in letters_for(lang)]


@pytest.mark.parametrize("form", ["lower", "upper", "accented"])
@pytest.mark.parametrize(("lang", "letter"), _SUITE_LETTERS)
def test_the_checker_catches_every_letter_in_any_case_or_accented_form(
    lang: Lang, letter: str, form: str
) -> None:
    """The suite forbids vowels too, and its template promises "any case or accented form":
    the checker, called as the suite calls it, counts each such letter once (the checker
    documents `forbidden` as consonants, so this is behaviour no API promises). German's
    template states case and the umlauts' fold (spec D18; `tests/test_german_claims.py`)."""
    shown = {"lower": letter, "upper": letter.upper(), "accented": _accented(letter)}[form]
    filler = free_words(letter, lang)[0]
    text = f"{filler} {shown}{filler} {filler}"
    report = check(PROCEDURE_ID, text, lang=lang, **{"forbidden": letter})
    assert [v.rule for v in report.violations] == [FORBIDDEN_LETTER], (shown, report.violations)


def test_mean_forbidden_hits_is_over_failed_answers_only() -> None:
    """Every other answer passes; the others carry one stray letter: the mean over the failed
    answers is 1, over every answer it would be 1/2."""
    fake = _answering(lambda i, t: stray_letter(t) if i % 2 else witness(t))
    agg = _run(fake, n=2).aggregates
    assert agg.pass_at_1 == 0.5 and agg.mean_forbidden_hits == 1.0


def test_the_suites_floor_is_graded() -> None:
    """D10: at least 150 words, enforced as an open row's floor: a short clean answer fails
    with `below_word_floor` and scores words/floor; the checker alone passes it."""
    short = 100
    fake = _answering(lambda i, t: " ".join(witness(t).split()[:short]))
    agg = _run(fake).aggregates
    assert agg.pass_at_1 == 0.0 and agg.checker_pass_at_1 == 1.0
    assert agg.score_at_1 == pytest.approx(short / LIPOGRAM_WORDS)
    assert agg.violation_rules == {BELOW_WORD_FLOOR: len(SIZES)}
    assert agg.mean_forbidden_hits == 0.0, "a floor-only failure has no hits"
    assert set(agg.by_length) == {"missed"} and agg.length_met_rate == 0.0


def test_a_lipogram_repair_is_the_constraints_feedback() -> None:
    """D10: a stray letter's `expected` and `found` give no answer away."""
    result = _run(stray_letter_fake, repair_rounds=1)
    assert result.manifest.feedback_template_version == FEEDBACK_TEMPLATE_VERSION
    for record in result.records:
        (repair,) = record.repairs
        assert record.report is not None
        assert repair.prompt == render_feedback(record.report, "en", record.length)
        assert FORBIDDEN_LETTER in repair.prompt
    assert result.aggregates.repair_at_k == [0.0, 0.0]


def test_the_word_source_names_the_lexicon_the_draw_reads() -> None:
    """Its filter selects exactly `mint.lexicon`'s words, from the lexicon (by its digest, R184)
    and band the constraints suite's source names."""
    source = lipograms_module.word_source("en")
    match = re.fullmatch(
        r"(graded_words:sha256=\w{64}):band<=(\d+):len(\d+)-(\d+):ascii-lower", source
    )
    assert match is not None, source
    lexicon_prefix, band, low, high = match.groups()
    assert mint_word_source("en").startswith(f"{lexicon_prefix}:band<={band}:")
    assert words_between("en", int(low), int(high)) == lexicon("en")
    assert min(map(len, lexicon("en"))) >= int(low) and max(map(len, lexicon("en"))) <= int(high)


def test_a_lipogram_run_records_its_suite_version_and_constants(tmp_path: Path) -> None:
    journal = tmp_path / "run.json.jsonl"
    result = _run(witness_fake, journal=journal)
    m = result.manifest
    assert (m.suite, m.lipogram_template_version) == ("lipograms", LIPOGRAM_TEMPLATE_VERSION)
    assert m.lipogram_constants == drawing_constants()
    assert (m.ladder, m.lipogram_length_template_version) == ("size", None)
    assert (m.compose, m.transform_template_version, m.level) == (None, None, "easy")
    assert m.word_floor == LIPOGRAM_WORDS
    assert m.word_source == lipograms_module.word_source("en")
    assert RunResult.model_validate_json(result.model_dump_json()) == result
    lines = journal.read_text(encoding="utf-8").splitlines()
    assert Manifest.model_validate_json(lines[0]).suite == "lipograms"


_LIPOGRAM_MANIFEST = ("lipogram_template_version", "lipogram_constants")
_LIPOGRAM_AGGREGATES = (
    "by_size",
    "mean_forbidden_hits",
    "letter_avoidance",
    "pass_at_1_low",
    "pass_at_1_high",
)
#: Lipogram-only, but optional: lipogram results written before it existed lack it (spec D11).
_LETTER_MANIFEST = "letter_frequencies_version"
#: Likewise: lipogram results written before ladders have none, and are size runs (D11 §1).
_LADDER_MANIFEST = "ladder"


def test_other_suites_results_gain_no_lipogram_keys() -> None:
    """Constraints and transforms stay byte-identical: the new fields are omitted, not null."""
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
        assert not {*_LIPOGRAM_MANIFEST, _LETTER_MANIFEST, _LADDER_MANIFEST} & set(data["manifest"])
        assert not set(_LIPOGRAM_AGGREGATES) & set(data["aggregates"])
    lipogram = json.loads(_run(stray_letter_fake).model_dump_json())
    assert {*_LIPOGRAM_MANIFEST, _LETTER_MANIFEST, _LADDER_MANIFEST} <= set(lipogram["manifest"])
    assert set(_LIPOGRAM_AGGREGATES) <= set(lipogram["aggregates"])
    assert "transform_template_version" not in lipogram["manifest"]
    assert "by_row" not in lipogram["aggregates"]


def test_a_result_refuses_lipogram_records_in_another_suite() -> None:
    data = json.loads(_run(witness_fake).model_dump_json())
    lipogram_only = ("suite", *_LIPOGRAM_MANIFEST, _LETTER_MANIFEST, _LADDER_MANIFEST)
    bare = {k: v for k, v in data["manifest"].items() if k not in lipogram_only}
    with pytest.raises(ValueError, match="suite"):
        RunResult.model_validate({**data, "manifest": bare})


@pytest.mark.parametrize(
    "change",
    [
        {"suite": None},
        {"lipogram_template_version": None},
        {"lipogram_constants": None},
        {"suite": "transforms"},
        {"level": "hard"},
        {"compose": 2, "composition_version": "x", "composite_template_version": "1"},
    ],
)  # fmt: skip
def test_a_manifest_refuses_a_half_levelled_or_composed_lipogram_suite(
    change: dict[str, Any],
) -> None:
    manifest = _run(witness_fake).manifest.model_dump()
    Manifest.model_validate(manifest)
    with pytest.raises(ValueError):
        Manifest.model_validate({**manifest, **change})


def test_a_constraints_manifest_refuses_lipogram_fields() -> None:
    manifest = _run(witness_fake).manifest.model_dump()
    lipogram_only = ("suite", *_LIPOGRAM_MANIFEST, _LETTER_MANIFEST, _LADDER_MANIFEST)
    clean = {k: v for k, v in manifest.items() if k not in lipogram_only}
    Manifest.model_validate(clean)
    for name in _LIPOGRAM_MANIFEST:
        with pytest.raises(ValueError, match="go together"):
            Manifest.model_validate({**clean, name: manifest[name]})
    for name in (_LETTER_MANIFEST, _LADDER_MANIFEST):
        with pytest.raises(ValueError, match="goes with suite lipograms"):
            Manifest.model_validate({**clean, name: manifest[name]})


def test_a_lipogram_manifest_from_before_the_letter_table_loads() -> None:
    """Lipogram results written before spec D11 have no `letter_frequencies_version`."""
    manifest = _run(witness_fake).manifest.model_dump()
    del manifest[_LETTER_MANIFEST]
    assert Manifest.model_validate(manifest).letter_frequencies_version is None


# --- the CLI ---------------------------------------------------------------------------------


def test_a_fake_lipogram_run_passes_and_says_so(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "lipograms", "--n", "2"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert f"suite=lipograms word floor={LIPOGRAM_WORDS}" in result.output
    assert "pass@1=1.000" in result.output and "extraction failure rate=0.000" in result.output
    sizes = " ".join(f"{s}=2/1.000" for s in SIZES)
    assert f"pass@1 by size (scored/pass@1): {sizes}" in result.output
    assert "mean forbidden letters per failed answer=n/a" in result.output
    assert "pass@1 by shape" not in result.output and "level proof" not in result.output
    loaded = RunResult.load(out)
    assert loaded.manifest.suite == "lipograms" and len(loaded.records) == 2 * len(SIZES)


def test_the_lipogram_summary_prints_the_mean_hits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli_module._summary(_run(stray_letter_fake), tmp_path / "result.json")
    out = capsys.readouterr().out
    assert "mean forbidden letters per failed answer=1.000" in out
    assert f"failure classes: {failure_class(FORBIDDEN_LETTER)}={len(SIZES)}" in out


@pytest.mark.parametrize(
    ("extra", "hint"),
    [
        (["--compose", "2"], "--compose"),
        (["--fixture-params"], "--fixture-params"),
        (["--level", "medium"], "--level"),
    ],
)
def test_lipograms_with_compose_fixtures_or_a_level_is_a_usage_error(
    tmp_path: Path, extra: list[str], hint: str
) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "lipograms", *extra, "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and hint in result.output and not out.exists()


def test_a_failed_draw_at_plan_time_is_a_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No traceback and nothing written: the draw fails before any model call."""
    monkeypatch.setattr(lipograms_module, "MIN_WORDS_LEFT", len(lexicon("en")) + 1)
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "lipograms", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and isinstance(result.exception, SystemExit)
    output = " ".join(result.output.split())
    assert "error: cannot plan --suite lipograms" in output and "nothing written" in output
    assert not out.exists() and not out.with_name(out.name + ".jsonl").exists()
