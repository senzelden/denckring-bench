"""The vigilance suite (spec D11 §3): the rows and their draws (the pool's samplers and D11's
narrowed univocalic and letter-bank draws), the witnesses at the floor, the prompts (the
constraints templates and the levels' floor line), the run, its per-row and letter aggregates,
the manifest, the snapshot and the CLI. No network."""

import hashlib
import json
import random
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest
import versioned_snapshot
from denckring import Lang, check, get_pack
from typer.testing import CliRunner

import denckring_bench.cli as cli_module
from denckring_bench import vigilance as vigilance_module
from denckring_bench.chronograms import chronogram_rows
from denckring_bench.cli import app
from denckring_bench.fakes import apply_fake, golden_fake, stray_letter_fake, witness_fake
from denckring_bench.letters import letter_frequencies, letter_frequencies_version
from denckring_bench.levels import BELOW_WORD_FLOOR, count_words, recorded_shape
from denckring_bench.lipograms import FORBIDDEN_LETTER, lipogram_rows
from denckring_bench.manifest import Manifest, RunResult
from denckring_bench.mint import Instance, lexicon, mint, mintable_pool
from denckring_bench.models import FakeModel, SamplingParams
from denckring_bench.prompts import (
    _FENCE_INSTRUCTION,
    _WORD_FLOOR,
    VIGILANCE_TEMPLATE_VERSION,
    render_prompt,
)
from denckring_bench.run import instance_seed, plan_instances, run
from denckring_bench.taxonomy import failure_class, mapped_rules, vigilance_rules
from denckring_bench.templates import Suite, render_hint, template, templates
from denckring_bench.transforms import transform_rows
from denckring_bench.vigilance import (
    BANK_LETTERS,
    BANK_SIZES,
    LETTER_ROWS,
    MAX_ATTEMPTS,
    MIN_WORDS,
    NARROWED,
    ROWS,
    UNFLOORED,
    UNIVOCALIC_VOWELS,
    VIGILANCE_WORDS,
    NoVigilanceDraw,
    VigilanceMismatch,
    bank_words,
    constants,
    draw_bank,
    forbidden_letters,
    letter_report,
    mint_vigilance,
    stray,
    tautogram_initials,
    univocalic_words,
    usable_bank,
    vigilance_key,
    vigilance_rows,
    witness,
)

#: Seeds per row the proof and the draw tests run over.
PROOF_SEEDS = range(60)

#: The rows that keep their own pool sampler (rulings R106, R110).
POOL_DRAWN = [pid for pid in ROWS if pid not in NARROWED]


def test_the_constants_are_spec_d11s() -> None:
    assert ROWS == (
        "univocalic", "bivocalic", "letter_bank", "prisoners_constraint", "tautogram",
        "serial_lipogram",
    )  # fmt: skip
    assert (150, frozenset({"serial_lipogram"})) == (VIGILANCE_WORDS, UNFLOORED)
    assert UNIVOCALIC_VOWELS == ("a", "e", "i", "o")
    assert (BANK_SIZES, MIN_WORDS) == ((8, 10), 100)
    assert NARROWED == ("univocalic", "letter_bank", "tautogram")


def test_the_bank_letters_are_the_ten_commonest_in_english() -> None:
    table = letter_frequencies()
    assert "".join(sorted(table, key=lambda c: -table[c])[:10]) == BANK_LETTERS


def test_every_suite_row_is_a_mintable_pool_row() -> None:
    """So the constraints D6 guards hold every template the suite reads."""
    pool = {r.procedure_id for r in mintable_pool("en")[0]}
    assert set(ROWS) <= pool


# --- the draws -------------------------------------------------------------------------------


@pytest.mark.parametrize("vowel", UNIVOCALIC_VOWELS)
def test_every_univocalic_vowel_leaves_enough_words(vowel: str) -> None:
    assert len(univocalic_words(vowel, "en")) >= MIN_WORDS


def test_the_univocalic_vowel_is_drawn_from_d11s_four_by_the_suites_generator() -> None:
    drawn = set()
    for seed in PROOF_SEEDS:
        vowel = mint_vigilance("univocalic", "en", seed).params["vowel"]
        expected = random.Random(vigilance_key(seed, "univocalic", "en")).choice(UNIVOCALIC_VOWELS)
        assert vowel == expected
        drawn.add(vowel)
    assert drawn == set(UNIVOCALIC_VOWELS)


def test_every_bank_is_8_to_10_common_letters_leaving_enough_words() -> None:
    sizes = set()
    for seed in PROOF_SEEDS:
        bank = mint_vigilance("letter_bank", "en", seed).params["bank"]
        assert bank == "".join(sorted(set(bank))) and set(bank) <= set(BANK_LETTERS)
        assert BANK_SIZES[0] <= len(bank) <= BANK_SIZES[1]
        words = bank_words(bank, "en")
        assert len(words) >= MIN_WORDS and set(bank) <= {c for w in words for c in w}
        sizes.add(len(bank))
    assert sizes == set(range(BANK_SIZES[0], BANK_SIZES[1] + 1))


def test_a_bank_is_refused_below_the_floor_or_with_an_unusable_letter() -> None:
    banks = ["".join(c) for c in combinations(BANK_LETTERS, BANK_SIZES[0])]
    for bank in banks:
        enough = len(bank_words(bank, "en")) >= MIN_WORDS
        assert usable_bank(bank, "en") == enough, bank
    assert not all(usable_bank(bank, "en") for bank in banks), "the floor never binds"
    assert len(bank_words("etaoinsrdq", "en")) >= MIN_WORDS
    assert not usable_bank("etaoinsrdq", "en"), "q is in no word of the bank"


def test_a_refused_bank_is_redrawn_from_the_same_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused: list[str] = []

    def first_refused(bank: str, lang: str) -> bool:
        if not refused:
            refused.append(bank)
            return False
        return True

    monkeypatch.setattr(vigilance_module, "usable_bank", first_refused)
    rng = random.Random("x")
    size = rng.randint(*BANK_SIZES)
    first = "".join(sorted(rng.sample(BANK_LETTERS, size)))
    second = "".join(sorted(rng.sample(BANK_LETTERS, size)))
    assert draw_bank(random.Random("x"), "en") == second and refused == [first]


def test_exhausting_the_bank_draws_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def refuse(bank: str, lang: str) -> bool:
        calls.append(bank)
        return False

    monkeypatch.setattr(vigilance_module, "usable_bank", refuse)
    with pytest.raises(NoVigilanceDraw):
        draw_bank(random.Random(1), "en")
    assert len(calls) == MAX_ATTEMPTS


def _usable_words(instance: Instance) -> int:
    """The everyday words that meet the instance's letter rule on their own (for a serial
    lipogram, the fewest of any part's)."""
    pack, words, params = get_pack("en"), lexicon("en"), instance.params
    vowels = pack.vowels()
    if instance.procedure_id == "univocalic":
        return len(univocalic_words(params["vowel"], "en"))
    if instance.procedure_id == "bivocalic":
        return sum(
            bool(set(w) & vowels) and set(w) & vowels <= set(params["vowels"]) for w in words
        )
    if instance.procedure_id == "letter_bank":
        return len(bank_words(params["bank"], "en"))
    if instance.procedure_id == "prisoners_constraint":
        return sum(not any(pack.exceeds_x_height(c) for c in w) for w in words)
    if instance.procedure_id == "tautogram":
        return sum(w.startswith(params["initial"]) for w in words)
    return min(sum(c not in w for w in words) for c in pack.alphabet())


@pytest.mark.parametrize("pid", ROWS)
def test_every_draw_leaves_enough_everyday_words(pid: str) -> None:
    """Ruling R110: every vigilance draw leaves at least `MIN_WORDS` everyday words."""
    for seed in PROOF_SEEDS:
        instance = mint_vigilance(pid, "en", seed)
        assert _usable_words(instance) >= MIN_WORDS, (pid, instance.params)


def test_the_tautogram_initials_are_the_letters_starting_enough_words() -> None:
    words = lexicon("en")
    for letter in get_pack("en").alphabet():
        enough = sum(w.startswith(letter) for w in words) >= MIN_WORDS
        assert (letter in tautogram_initials("en")) == enough, letter
    assert "x" not in tautogram_initials("en")
    for seed in PROOF_SEEDS:
        initial = mint_vigilance("tautogram", "en", seed).params["initial"]
        rng = random.Random(vigilance_key(seed, "tautogram", "en"))
        assert initial == rng.choice(tautogram_initials("en"))


@pytest.mark.parametrize("pid", ["univocalic", "letter_bank", "tautogram"])
def test_every_narrowed_draw_varies_across_seeds(pid: str) -> None:
    """More than one setting qualifies for each narrowed row, so the draws must not collapse
    to one (a 10-letter bank alone may: one bank qualifies)."""
    params = [mint_vigilance(pid, "en", seed).params for seed in PROOF_SEEDS]
    assert len({json.dumps(p, sort_keys=True) for p in params}) > 1
    if pid == "letter_bank":
        for size in range(BANK_SIZES[0], BANK_SIZES[1] + 1):
            qualifying = [
                b for b in ("".join(c) for c in combinations(sorted(BANK_LETTERS), size))
                if usable_bank(b, "en")
            ]  # fmt: skip
            drawn = {p["bank"] for p in params if len(p["bank"]) == size}
            assert drawn <= set(qualifying)
            if len(qualifying) > 1:
                assert len(drawn) > 1, size


@pytest.mark.parametrize("pid", ROWS)
def test_every_witness_is_built_from_everyday_words(pid: str) -> None:
    """Ruling R110 and review M3: no witness reaches past the everyday lexicon, and a letter
    bank's is words, not the bank string."""
    words = set(lexicon("en"))
    for seed in PROOF_SEEDS[:20]:
        instance = mint_vigilance(pid, "en", seed)
        used = set(witness(instance).replace(".", " ").split())
        assert used <= words, (pid, sorted(used - words)[:5])


def test_a_bank_witness_uses_every_bank_letter_before_it_repeats() -> None:
    """Review M3: the cover comes first, so every bank letter is used whatever the floor."""
    for seed in PROOF_SEEDS:
        instance = mint_vigilance("letter_bank", "en", seed)
        bank = instance.params["bank"]
        head = witness(instance).rstrip(".").split()[: len(bank)]
        assert set(bank) <= set("".join(head)), (bank, head)


@pytest.mark.parametrize("pid", POOL_DRAWN)
def test_every_other_row_draws_as_the_constraints_suite_does(pid: str) -> None:
    """Rulings R106, R110: only the narrowed rows' draws replace a pool sampler."""
    for seed in PROOF_SEEDS[:20]:
        assert mint_vigilance(pid, "en", seed).params == mint(pid, "en", seed).params


def test_an_unknown_row_is_refused() -> None:
    with pytest.raises(ValueError, match="rows"):
        mint_vigilance("lipogram", "en", 1)


# --- the proof -------------------------------------------------------------------------------


@pytest.mark.parametrize("pid", ROWS)
def test_every_witness_passes_its_checker_and_its_floor(pid: str) -> None:
    for seed in PROOF_SEEDS:
        instance = mint_vigilance(pid, "en", seed)
        text = witness(instance)
        assert check(pid, text, lang="en", **instance.params).satisfied, (seed, instance.params)
        if pid in UNFLOORED:
            assert instance.words is None
        else:
            assert instance.words == VIGILANCE_WORDS
            assert count_words(text, "en") >= VIGILANCE_WORDS


def test_a_witness_failure_at_minting_is_an_error_never_a_redraw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vigilance_module, "row_witness", lambda instance: "a short text")
    with pytest.raises(VigilanceMismatch):
        mint_vigilance("prisoners_constraint", "en", 1)


def test_a_witness_short_of_the_floor_fails_the_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vigilance_module, "row_witness", lambda instance: "anna saw an ant")
    with pytest.raises(VigilanceMismatch, match="4 words"):
        mint_vigilance("univocalic", "en", 3)


# --- the instance and the prompt -------------------------------------------------------------


def test_a_vigilance_instance_serialises_with_its_suite_and_floor() -> None:
    data = json.loads(mint_vigilance("tautogram", "en", 1).model_dump_json())
    assert (data["suite"], data["words"], data["level"]) == ("vigilance", 150, "easy")
    assert "word_floor" in data and data["word_floor"] is None
    data = json.loads(mint_vigilance("serial_lipogram", "en", 1).model_dump_json())
    assert data["suite"] == "vigilance" and "words" not in data


@pytest.mark.parametrize(
    "change", [{"level": "hard"}, {"origin": "fixture", "seed": None}, {"word_floor": 150}]
)
def test_a_vigilance_instance_is_minted_at_easy_its_floor_in_words(change: dict[str, Any]) -> None:
    data = mint_vigilance("tautogram", "en", 1).model_dump()
    with pytest.raises(ValueError):
        Instance.model_validate({**data, **change})


@pytest.mark.parametrize("pid", [p for p in ROWS if p not in UNFLOORED])
def test_a_floored_rows_prompt_is_the_pool_prompt_with_the_suites_floor(pid: str) -> None:
    """Ruling R105: the row's constraints template, the levels' floor line at 150, the fence:
    what a floored pool instance with these params renders."""
    instance = mint_vigilance(pid, "en", 1)
    hint = render_hint(pid, "en", instance.params)
    floor = _WORD_FLOOR["en"].format(floor=VIGILANCE_WORDS)
    assert render_prompt(instance) == f"{hint}\n\n{floor}\n\n{_FENCE_INSTRUCTION['en']}"
    pool = Instance(
        procedure_id=pid, lang="en", params=instance.params, seed=1, origin="minted",
        level="medium", word_floor=VIGILANCE_WORDS,
    )  # fmt: skip
    assert render_prompt(instance) == render_prompt(pool)


def test_serial_lipograms_prompt_is_the_constraints_prompt() -> None:
    for seed in PROOF_SEEDS[:5]:
        assert render_prompt(mint_vigilance("serial_lipogram", "en", seed)) == render_prompt(
            mint("serial_lipogram", "en", seed)
        )


def test_the_suite_reads_the_constraints_templates() -> None:
    for pid in ROWS:
        assert template(pid, "en", "vigilance") == templates("en")[pid]


def _vigilance_digest() -> str:
    """The rows' templates, the floor line, the fence instruction and the constants."""
    text = {pid: templates("en")[pid] for pid in ROWS}
    pinned = {
        "templates": text,
        "floor": _WORD_FLOOR["en"],
        "fence": _FENCE_INSTRUCTION["en"],
        "constants": constants(),
    }
    return hashlib.sha256(json.dumps(pinned, sort_keys=True).encode()).hexdigest()


def test_vigilance_text_and_draws_are_pinned_to_their_version() -> None:
    """The version covers the rows' text and the drawing constants; the draw and witness code
    are covered by the snapshot below."""
    assert (VIGILANCE_TEMPLATE_VERSION, _vigilance_digest()) == (
        "2",
        "9574919d15c23ab6dcbdd5fee9143236ee623601d71453c295fe4d11087967fc",
    ), "vigilance text or draws changed: bump VIGILANCE_TEMPLATE_VERSION and update this pin"


def test_the_pinned_constants_cover_the_lexicon(monkeypatch: pytest.MonkeyPatch) -> None:
    before = constants()
    monkeypatch.setattr(vigilance_module, "lexicon", lambda lang: lexicon(lang)[1:])
    assert constants() != before


#: Every row, seeds `SNAPSHOT_SEEDS`: each instance's JSON, its prompt and its witness's hash,
#: with the pinned digest, written at the version it records, with an append-only history.
#: Regenerate after a deliberate change, with the version bumped first:
#: `uv run python -c "import test_vigilance as t; t.write_snapshot()"` from `tests/`.
SNAPSHOT = Path(__file__).parent / "data" / "vigilance-snapshot.json"
SNAPSHOT_SEEDS = (1, 2)


def _snapshot_versions() -> dict[str, str]:
    return {"vigilance_template_version": VIGILANCE_TEMPLATE_VERSION}


def _snapshot() -> dict[str, Any]:
    entries = [
        {
            "instance": json.loads(i.model_dump_json()),
            "prompt": render_prompt(i),
            "witness_sha256": hashlib.sha256(witness(i).encode()).hexdigest(),
        }
        for pid in ROWS
        for seed in SNAPSHOT_SEEDS
        for i in [mint_vigilance(pid, "en", seed)]
    ]
    return {"text": {"templates_and_constants": _vigilance_digest()}, "entries": entries}


def write_snapshot() -> None:
    versioned_snapshot.write(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_vigilance_instances_and_prompts_match_their_snapshot() -> None:
    versioned_snapshot.check(SNAPSHOT, _snapshot_versions(), _snapshot())


# --- the letter rows -------------------------------------------------------------------------


def _with_letter(text: str, letter: str) -> str:
    first, rest = text.split(" ", 1)
    return f"{letter}{first} {rest}"


#: The languages the vigilance suite has text in (spec D18).
LANGS: tuple[Lang, ...] = ("en", "de")


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("pid", list(LETTER_ROWS))
def test_each_forbidden_letter_is_one_violation_of_the_rows_letter_rule(
    pid: str, lang: Lang
) -> None:
    """Ruling R107: the forbidden set is the checker's. Every letter in it, added once to the
    witness, is one violation of the row's letter rule; every other letter is none."""
    for seed in PROOF_SEEDS[:3]:
        instance = mint_vigilance(pid, lang, seed)
        forbidden = forbidden_letters(instance)
        assert forbidden
        for letter in get_pack(lang).alphabet():
            report = check(pid, _with_letter(witness(instance), letter), lang=lang,
                           **instance.params)  # fmt: skip
            rules = [v.rule for v in report.violations if v.rule == LETTER_ROWS[pid]]
            assert len(rules) == (letter in forbidden), (pid, instance.params, letter)


def test_the_prisoners_set_is_the_one_its_prompt_names() -> None:
    instance = mint_vigilance("prisoners_constraint", "en", 1)
    named = templates("en")["prisoners_constraint"].split("avoid ", 1)[1].rstrip(".")
    assert forbidden_letters(instance) == "".join(named.replace(" and ", ", ").split(", "))


#: An ASCII sentence with tall and short letters and every vowel, per language.
SAMPLE_SENTENCES: dict[str, str] = {
    "en": "The quick brown fox jumps over.",
    "de": "Der schnelle braune Fuchs springt quer.",
}


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("pid", list(LETTER_ROWS))
def test_the_lipogram_checker_counts_the_rows_own_hits(pid: str, lang: Lang) -> None:
    """Ruling R107: hits are counted by the lipogram checker on the row's set; on ASCII text
    they are the row checker's own letter violations."""
    for seed in PROOF_SEEDS[:5]:
        instance = mint_vigilance(pid, lang, seed)
        for text in (witness(instance), stray(instance), SAMPLE_SENTENCES[lang]):
            own = check(pid, text, lang=lang, **instance.params)
            counted = letter_report(instance, text)
            hits = sum(v.rule == FORBIDDEN_LETTER for v in counted.violations)
            assert hits == sum(v.rule == LETTER_ROWS[pid] for v in own.violations), text


def test_on_accented_text_prisoners_hits_may_be_fewer_than_its_violations() -> None:
    """Ruling R107: the prisoners checker counts an accented letter as tall (its accent rises
    above the x-height), the lipogram checker folds it to its base letter. The counted hits
    never exceed the row's own violations, a counted hit always fails the row, and "é" is a
    violation there and no hit here."""
    instance = mint_vigilance("prisoners_constraint", "en", 1)
    for text in ("a nice ease, ménage, é", "a nice é", "a nice ease", "ménage"):
        own = check("prisoners_constraint", text, lang="en")
        violations = sum(v.rule == LETTER_ROWS["prisoners_constraint"] for v in own.violations)
        hits = sum(v.rule == FORBIDDEN_LETTER for v in letter_report(instance, text).violations)
        assert hits <= violations and (hits == 0 or not own.satisfied), text
    own = check("prisoners_constraint", "a nice é", lang="en")
    assert not own.satisfied and letter_report(instance, "a nice é").satisfied


def test_the_vigilance_pin_reads_the_constraints_template_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review M4: a vigilance row's template is the constraints file's (which
    `PROMPT_TEMPLATE_VERSION` pins), and editing it moves the vigilance pin too."""
    before = _vigilance_digest()
    edited = {**templates("en"), "tautogram": "Write only words starting {initial}."}
    monkeypatch.setitem(globals(), "templates", lambda lang: edited)
    assert _vigilance_digest() != before


def test_only_the_letter_rows_have_a_forbidden_set() -> None:
    for pid in ROWS:
        instance = mint_vigilance(pid, "en", 1)
        assert (forbidden_letters(instance) is not None) == (pid in LETTER_ROWS)
    with pytest.raises(ValueError, match="letter row"):
        letter_report(mint_vigilance("tautogram", "en", 1), "text")


@pytest.mark.parametrize("lang", LANGS)
def test_the_letter_rules_are_ones_the_rows_can_emit(lang: Lang) -> None:
    assert set(LETTER_ROWS.values()) <= vigilance_rules(lang)


# --- the run ---------------------------------------------------------------------------------

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 3, tzinfo=UTC)


def _plan(n: int = 1, seed: int = 1) -> list[Instance]:
    plan = plan_instances(
        vigilance_rows("en")[0], lang="en", seed=seed, n=n, origin="minted", suite="vigilance"
    )
    assert all(isinstance(i, Instance) for i in plan)
    return list(plan)


def _run(fake: Any, *, n: int = 1, repair_rounds: int = 0) -> RunResult:
    model: FakeModel = fake(_plan(n))
    return run(
        vigilance_rows("en")[0], model, PARAMS, lang="en", seed=1, n=n, origin="minted",
        limit=None, excluded=[], clock=lambda: CLOCK, repair_rounds=repair_rounds,
        suite="vigilance",
    )  # fmt: skip


def test_the_suites_rows_are_proven_by_construction() -> None:
    rows, excluded = vigilance_rows("en")
    assert [r.procedure_id for r in rows] == list(ROWS) and excluded == []
    assert not any(r.external_proof for r in rows)


def test_the_plan_is_n_instances_per_row_from_the_instance_seeds() -> None:
    plan = _plan(n=3, seed=7)
    assert [i.procedure_id for i in plan] == [pid for pid in ROWS for _ in range(3)]
    assert plan == [mint_vigilance(p, "en", instance_seed(7, k)) for p in ROWS for k in range(3)]


@pytest.mark.parametrize("change", [{"level": "medium"}, {"compose": 2}, {"origin": "fixture"}])
def test_vigilance_rows_are_minted_easy_and_not_composed(change: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {"lang": "en", "seed": 1, "n": 1, "origin": "minted"}
    with pytest.raises(ValueError, match="vigilance"):
        plan_instances(vigilance_rows("en")[0], **{**kwargs, **change}, suite="vigilance")


def test_the_vigilance_plan_refuses_another_row() -> None:
    with pytest.raises(ValueError, match="rows"):
        plan_instances(lipogram_rows("en")[0], lang="en", seed=1, n=1, origin="minted",
                       suite="vigilance")  # fmt: skip


def test_the_witness_fake_passes_everything() -> None:
    result = _run(witness_fake, n=2)
    agg = result.aggregates
    assert (agg.instances, agg.pass_at_1, agg.pass_at_1_strict) == (2 * len(ROWS), 1, 1)
    assert agg.vigilance is not None and list(agg.vigilance.by_row) == list(ROWS)
    for pid, row in agg.vigilance.by_row.items():
        assert (row.instances, row.pass_at_1, row.pass_at_1_high) == (2, 1.0, 1.0)
        assert row.floor == (None if pid in UNFLOORED else VIGILANCE_WORDS)
        assert (row.letter_avoidance is not None) == (pid in LETTER_ROWS)
        if row.letter_avoidance is not None:
            assert (row.letter_avoidance.hits, row.letter_avoidance.avoidance_ratio) == (0, 1.0)
    pooled = agg.vigilance.letter_avoidance
    assert pooled is not None and pooled.answers == 2 * len(LETTER_ROWS)
    assert pooled.words == 2 * len(LETTER_ROWS) * VIGILANCE_WORDS
    assert agg.pass_at_1_low is not None and agg.pass_at_1_high == 1.0
    for record in result.records:
        assert isinstance(record.instance, Instance)
        pid = record.instance.procedure_id
        assert (record.row_shape, record.level_proof) == (recorded_shape(pid), None)
        if pid in UNFLOORED:
            assert record.length is None
        else:
            assert record.length is not None and record.length.met
            assert (record.length.floor, record.length.ceiling) == (VIGILANCE_WORDS, None)
    assert set(agg.by_proof) == {"constructed"} and agg.by_level_proof == {}


def test_the_stray_letter_fake_fails_every_row() -> None:
    result = _run(stray_letter_fake, n=2)
    agg = result.aggregates
    assert agg.pass_at_1 == 0.0 and agg.scored == 2 * len(ROWS)
    assert agg.vigilance is not None
    for pid, row in agg.vigilance.by_row.items():
        assert row.pass_at_1 == 0.0 and row.pass_at_1_low == 0.0, pid
        if pid in LETTER_ROWS:
            assert row.letter_avoidance is not None and row.letter_avoidance.hits >= 2
    assert agg.length_met_rate == 1.0
    assert "unmapped" not in agg.failure_classes
    assert set(agg.violation_rules) >= set(LETTER_ROWS.values())


def test_the_letter_metrics_count_hits_per_100_words_against_the_forbidden_set() -> None:
    result = _run(stray_letter_fake)
    agg = result.aggregates
    assert agg.vigilance is not None
    row = agg.vigilance.by_row["prisoners_constraint"].letter_avoidance
    assert row is not None and row.answers == 1
    (record,) = [
        r
        for r in result.records
        if isinstance(r.instance, Instance) and r.instance.procedure_id == "prisoners_constraint"
    ]
    assert isinstance(record.instance, Instance)
    assert record.report is not None and record.extraction is not None
    hits = sum(v.rule == "tall_or_deep_letter" for v in record.report.violations)
    assert row.hits == hits and row.hits_per_100_words == 100 * hits / VIGILANCE_WORDS
    table = letter_frequencies()
    letters = letter_report(record.instance, record.extraction.text or "").metrics["letters"]
    expected = letters * sum(table[c] for c in "bdfghjklpqty")
    assert row.avoidance_ratio == pytest.approx(1 - hits / expected)


def test_a_short_answer_fails_its_floor_and_serial_lipogram_has_none() -> None:
    def short(plan: list[Instance]) -> FakeModel:
        answers = {
            render_prompt(t): "```\n" + witness(t).split("\n")[0][:60] + "\n```" for t in plan
        }
        return FakeModel(lambda p: answers[p], id="short")

    agg = _run(short).aggregates
    assert agg.vigilance is not None
    assert agg.violation_rules.get(BELOW_WORD_FLOOR) == len(ROWS) - len(UNFLOORED)


# --- the manifest and the result -------------------------------------------------------------


def test_a_vigilance_run_records_its_suite_version_and_constants() -> None:
    result = _run(witness_fake)
    m = result.manifest
    assert (m.suite, m.vigilance_template_version) == ("vigilance", VIGILANCE_TEMPLATE_VERSION)
    assert m.vigilance_constants == constants()
    assert m.letter_frequencies_version == letter_frequencies_version()
    assert (m.word_floor, m.level) == (VIGILANCE_WORDS, "easy")
    assert (m.lipogram_template_version, m.ladder, m.chronogram_template_version) == (None,) * 3
    assert m.word_source == vigilance_module.word_source("en")
    assert RunResult.model_validate_json(result.model_dump_json()) == result


_VIGILANCE_MANIFEST = ("vigilance_template_version", "vigilance_constants")


def test_other_suites_results_gain_no_vigilance_keys() -> None:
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
    results = [constraints, transforms]
    suites: tuple[tuple[Suite, Any], ...] = (
        ("lipograms", lipogram_rows),
        ("chronogram", chronogram_rows),
    )
    for suite, find in suites:
        rows = find("en")[0]
        plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite=suite)
        results.append(
            run(
                rows,
                witness_fake(plan),
                PARAMS,
                lang="en",
                seed=1,
                n=1,
                origin="minted",
                limit=None,
                excluded=[],
                clock=lambda: CLOCK,
                suite=suite,
            )  # fmt: skip
        )
    for result in results:
        data = json.loads(result.model_dump_json())
        assert not set(_VIGILANCE_MANIFEST) & set(data["manifest"])
        assert "vigilance" not in data["aggregates"]
    for result in results[:2]:
        data = json.loads(result.model_dump_json())
        assert "letter_frequencies_version" not in data["manifest"]
    data = json.loads(_run(witness_fake).model_dump_json())
    assert {*_VIGILANCE_MANIFEST, "letter_frequencies_version"} <= set(data["manifest"])
    assert {"vigilance", "pass_at_1_low", "pass_at_1_high"} <= set(data["aggregates"])
    others = {"by_size", "letter_avoidance", "by_words", "slip_rate", "by_row", "chronogram"}
    assert not others & set(data["aggregates"])


@pytest.mark.parametrize(
    "change",
    [
        {"suite": None},
        {"vigilance_template_version": None},
        {"vigilance_constants": None},
        {"letter_frequencies_version": None},
        {"vigilance_constants": {"rows": list(ROWS)}},
        {"word_floor": 100},
        {"suite": "lipograms"},
        {"level": "hard"},
        {"compose": 2, "composition_version": "x", "composite_template_version": "1"},
    ],
)  # fmt: skip
def test_a_manifest_refuses_an_inconsistent_vigilance_suite(change: dict[str, Any]) -> None:
    manifest = _run(witness_fake).manifest.model_dump()
    Manifest.model_validate(manifest)
    with pytest.raises(ValueError):
        Manifest.model_validate({**manifest, **change})


def test_a_constraints_manifest_refuses_vigilance_fields() -> None:
    manifest = _run(witness_fake).manifest.model_dump()
    drop = ("suite", "letter_frequencies_version", *_VIGILANCE_MANIFEST)
    clean = {k: v for k, v in manifest.items() if k not in drop}
    Manifest.model_validate(clean)
    for name in _VIGILANCE_MANIFEST:
        with pytest.raises(ValueError, match="go together"):
            Manifest.model_validate({**clean, name: manifest[name]})


def test_a_result_refuses_records_off_its_rows_or_floor() -> None:
    data = json.loads(_run(witness_fake).model_dump_json())
    record = data["records"][0]
    assert record["instance"]["procedure_id"] == "univocalic"
    stray_row = {**record, "instance": {**record["instance"], "words": 120}}
    with pytest.raises(ValueError, match="floor of 120"):
        RunResult.model_validate({**data, "records": [stray_row]})
    constants_ = {**data["manifest"]["vigilance_constants"], "rows": ["bivocalic"]}
    with pytest.raises(ValueError, match="no row"):
        RunResult.model_validate(
            {**data, "manifest": {**data["manifest"], "vigilance_constants": constants_}}
        )
    for change in ({"floor": record["length"]["floor"] + 1}, {"ceiling": 500}):
        length = {**record["length"], **change}
        with pytest.raises(ValueError, match="floor"):
            RunResult.model_validate({**data, "records": [{**record, "length": length}]})
    drop = ("suite", "letter_frequencies_version", *_VIGILANCE_MANIFEST)
    bare = {k: v for k, v in data["manifest"].items() if k not in drop}
    with pytest.raises(ValueError, match="suite"):
        RunResult.model_validate({**data, "manifest": bare})


# --- the taxonomy ----------------------------------------------------------------------------


def test_every_rule_the_vigilance_rows_can_emit_is_mapped() -> None:
    rules = vigilance_rules("en")
    assert set(LETTER_ROWS.values()) <= rules
    unmapped = rules - mapped_rules()
    assert not unmapped, f"add to data/failure_classes.toml: {sorted(unmapped)}"
    assert {failure_class(r) for r in LETTER_ROWS.values()} == {"excluded_letter"}


# --- the CLI ---------------------------------------------------------------------------------


def test_a_fake_vigilance_run_passes_and_says_so(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "vigilance", "--n", "2"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "suite=vigilance word floor=150 (none for serial_lipogram)" in result.output
    assert "pass@1=1.000" in result.output and "extraction failure rate=0.000" in result.output
    for pid in ROWS:
        floor = "none" if pid in UNFLOORED else VIGILANCE_WORDS
        assert f"row {pid} floor={floor}: scored=2 pass@1=1.000" in result.output
    assert "letter rows: forbidden letters per 100 words=0.000" in result.output
    assert "failure classes: none" in result.output
    assert "pass@1 by shape" not in result.output and "level proof" not in result.output
    loaded = RunResult.load(out)
    assert loaded.manifest.suite == "vigilance" and len(loaded.records) == 2 * len(ROWS)


def test_the_vigilance_summary_prints_each_rows_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli_module._summary(_run(stray_letter_fake), tmp_path / "result.json")
    out = capsys.readouterr().out
    assert "row univocalic floor=150: scored=1 pass@1=0.000" in out
    assert "row tautogram floor=150: scored=1 pass@1=0.000 (0.000-0.793)\n" in out
    assert "failure classes: excluded_letter=" in out


@pytest.mark.parametrize(
    ("extra", "hint"),
    [
        (["--compose", "2"], "--compose"),
        (["--fixture-params"], "--fixture-params"),
        (["--level", "medium"], "--level"),
        (["--ladder", "length"], "--ladder"),
    ],
)
def test_vigilance_with_compose_fixtures_a_level_or_a_ladder_is_a_usage_error(
    tmp_path: Path, extra: list[str], hint: str
) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "vigilance", *extra, "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and hint in result.output and not out.exists()


def test_a_failed_draw_at_plan_time_is_a_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vigilance_module, "usable_bank", lambda bank, lang: False)
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "vigilance", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and isinstance(result.exception, SystemExit)
    output = " ".join(result.output.split())
    assert "error: cannot plan --suite vigilance" in output and "nothing written" in output
    assert not out.exists() and not out.with_name(out.name + ".jsonl").exists()
