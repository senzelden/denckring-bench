"""Difficulty levels (plan 2026-09-30, Task C; spec D2, D4): shapes, floors, harder draws,
and the satisfiability flags, each held to evidence."""

import random
from typing import Any

import pytest
from denckring import InvalidParams, Lang, check, get

from denckring_bench import levels as levels_module
from denckring_bench import mint as mint_module
from denckring_bench.levels import (
    HARDER_LEVELS,
    LEVEL_UNPROVEN,
    LEVELS,
    WORD_FLOORS,
    LengthVerdict,
    Level,
    count_words,
    length_verdict,
    level_proof,
    level_unproven,
    levels_version,
    parse_levels,
    row_levels,
    word_floor,
)
from denckring_bench.mint import (
    COMMON_WORDS,
    FREQUENT_WORDS,
    LEVEL_INT_RANGES,
    LEVEL_SAMPLERS,
    LEVEL_WORD_LENGTHS,
    MIN_BANK_WORDS,
    MIN_MONOCONSONANTAL_WORDS,
    MIN_POSITIONAL_WORDS,
    MIN_USABLE_WORDS,
    TOP_LETTERS,
    WORD_LENGTHS,
    Instance,
    frequent_letters,
    lexicon,
    lexicon_source,
    mint,
    mintable_pool,
    positional_counts,
    rarest_vowel_sets,
    rng_key,
    word_source,
)
from denckring_bench.run import select_rows
from denckring_bench.templates import MalformedTemplateFile, placeholders, render_hint, template
from denckring_bench.tiers import Row, met_cases
from denckring_bench.witnesses import GOLDEN_ROWS, WITNESSES, witness

#: Seeds each medium and hard setting is witnessed at.
WITNESS_SEEDS = range(60)


@pytest.fixture(scope="module")
def pool() -> list[Row]:
    rows, _ = mintable_pool("en")
    return rows


def _pool_ids() -> list[str]:
    rows, _ = mintable_pool("en")
    return [r.procedure_id for r in rows]


# --- the levels file ------------------------------------------------------------------------


def test_every_pool_row_is_classified_and_no_entry_is_stale(pool: list[Row]) -> None:
    assert set(row_levels()) == {r.procedure_id for r in pool}


def test_both_shapes_occur_and_each_has_a_reason() -> None:
    shapes = {entry.shape for entry in row_levels().values()}
    assert shapes == {"open", "shaped"}
    assert all(entry.reason.strip() for entry in row_levels().values())


def test_the_levels_version_is_the_file_hash() -> None:
    assert len(levels_version()) == 64
    assert levels_version() == levels_version()


@pytest.mark.parametrize(
    "text",
    [
        "[other]\nx = 1\n",
        '[rows.a]\nshape = "round"\nreason = "r"\n'
        'medium = { proof = "proven", note = "n" }\nhard = { proof = "proven", note = "n" }\n',
        '[rows.a]\nshape = "open"\nreason = "r"\n'
        'medium = { proof = "maybe", note = "n" }\nhard = { proof = "proven", note = "n" }\n',
        '[rows.a]\nshape = "open"\nreason = ""\n'
        'medium = { proof = "proven", note = "n" }\nhard = { proof = "proven", note = "n" }\n',
        '[rows.a]\nshape = "open"\nreason = "r"\nmedium = { proof = "proven", note = "n" }\n',
        '[rows.a]\nshape = "open"\nreason = "r"\nextra = 1\n'
        'medium = { proof = "proven", note = "n" }\nhard = { proof = "proven", note = "n" }\n',
    ],
)
def test_a_malformed_levels_file_is_refused(text: str) -> None:
    with pytest.raises(MalformedTemplateFile):
        parse_levels(text, "test.toml")


# --- floors ---------------------------------------------------------------------------------


def test_floors_are_none_at_easy_and_grow_with_the_level() -> None:
    assert WORD_FLOORS["easy"] is None
    medium, hard = WORD_FLOORS["medium"], WORD_FLOORS["hard"]
    assert medium is not None and hard is not None and 0 < medium < hard


@pytest.mark.parametrize("pid", _pool_ids())
def test_only_open_rows_get_a_floor_and_only_above_easy(pid: str) -> None:
    for level in ("easy", "medium", "hard"):
        expected = WORD_FLOORS[level] if row_levels()[pid].shape == "open" else None
        assert word_floor(pid, level) == expected
        assert mint(pid, "en", 3, level).word_floor == expected


def test_easy_never_reads_the_levels_file(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> str:
        raise AssertionError("easy read the levels file")

    monkeypatch.setattr(levels_module, "_levels_file", refuse)
    levels_module.row_levels.cache_clear()
    try:
        assert mint("lipogram", "en", 1).word_floor is None
        assert level_proof("lipogram", "easy") is None
    finally:
        monkeypatch.undo()
        levels_module.row_levels.cache_clear()


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("", 0),
        ("One two three.", 3),
        ("Don't stop: it's fine", 4),  # an internal apostrophe keeps a word whole
        ("x-ray e.g. 42 -- !", 4),  # hyphens and full stops split; digits are no word
        ("café naïve", 2),
        ("```\nnot counted\n```", 2),  # the count is of whatever text it is given
    ],
)
def test_words_are_counted_by_the_packs_segmentation(text: str, words: int) -> None:
    assert count_words(text, "en") == words


def test_a_length_verdict_is_consistent_and_its_factor_caps_at_one() -> None:
    assert length_verdict("a b c", None, "en") is None
    missed = length_verdict("a b c", 6, "en")
    assert missed == LengthVerdict(words=3, floor=6, met=False)
    assert missed.factor == 0.5
    met = length_verdict("a b c d e f g", 6, "en")
    assert met is not None and met.met and met.factor == 1.0
    with pytest.raises(ValueError, match="met"):
        LengthVerdict(words=3, floor=6, met=True)
    with pytest.raises(ValueError, match="floor"):
        LengthVerdict(words=3, floor=0, met=True)


def test_an_easy_instance_has_no_floor_and_a_fixture_instance_is_easy() -> None:
    base: dict[str, Any] = {"procedure_id": "lipogram", "lang": "en", "params": {}}
    with pytest.raises(ValueError, match="easy"):
        Instance(**base, seed=1, origin="minted", level="easy", word_floor=100)
    with pytest.raises(ValueError, match="fixture"):
        Instance(**base, seed=None, origin="fixture", level="hard")
    old = Instance.model_validate({**base, "seed": 1, "origin": "minted"})
    assert (old.level, old.word_floor) == ("easy", None)


# --- draws ----------------------------------------------------------------------------------


def test_easy_keeps_the_pre_level_rng_key_and_levels_append_theirs() -> None:
    assert rng_key("lipogram", "en", 7) == "7:lipogram:en"
    assert rng_key("lipogram", "en", 7, "easy") == "7:lipogram:en"
    assert rng_key("lipogram", "en", 7, "hard") == "7:lipogram:en:hard"


@pytest.mark.parametrize("pid", _pool_ids())
def test_easy_minting_is_the_pre_level_draw(pid: str) -> None:
    """Easy draws with the easy samplers from the pre-level key, whatever `LEVEL_SAMPLERS` say."""
    text = template(pid, "en")
    assert text is not None
    for seed in (0, 1, 99):
        instance = mint(pid, "en", seed)
        assert mint(pid, "en", seed, "easy") == instance
        rng = random.Random(f"{seed}:{pid}:en")
        schema = get(pid).params_schema().get("properties", {})
        expected = {
            name: mint_module._draw(pid, name, "en", rng, schema.get(name), "easy")
            for name in sorted(set(placeholders(text)))
        }
        assert instance.params == expected


def test_levels_draw_independently(pool: list[Row]) -> None:
    # A row with no harder sampler draws as at easy, but from its own level-seeded generator.
    plain = [
        r.procedure_id
        for r in pool
        if template(r.procedure_id, "en")
        and placeholders(template(r.procedure_id, "en") or "")
        and not any(key[0] == r.procedure_id for key in LEVEL_SAMPLERS["medium"])
    ]
    assert plain
    for pid in plain:
        easy = [mint(pid, "en", s).params for s in range(40)]
        medium = [mint(pid, "en", s, "medium").params for s in range(40)]
        assert easy != medium, pid


def _placeholder_set(pid: str) -> set[str]:
    return set(placeholders(template(pid, "en") or ""))


@pytest.mark.parametrize("level", HARDER_LEVELS)
def test_every_level_sampler_fits_a_mintable_rows_placeholder_and_validates(
    level: Level, pool: list[Row]
) -> None:
    mintable = {r.procedure_id for r in pool}
    for (pid, param), sampler in LEVEL_SAMPLERS[level].items():
        assert pid in mintable and param in _placeholder_set(pid), (pid, param)
        base = mint(pid, "en", 0, level).params
        for draw in range(40):
            value = sampler(random.Random(draw), "en")
            try:
                render_hint(pid, "en", {**base, param: value})
            except InvalidParams as error:
                pytest.fail(f"{level} {pid}.{param} draws {value!r}: {error}")


@pytest.mark.parametrize("level", HARDER_LEVELS)
def test_level_integer_ranges_stay_in_the_schema_and_are_sampled(level: Level) -> None:
    for (pid, param), (low, high) in LEVEL_INT_RANGES[level].items():
        assert low <= high
        prop = get(pid).params_schema()["properties"][param]
        options = [prop, *prop.get("anyOf", [])]
        integer = next(o for o in options if o.get("type") == "integer")
        assert low >= integer.get("minimum", low) and high <= integer.get("maximum", high)
        drawn = {mint(pid, "en", s, level).params[param] for s in range(60)}
        assert drawn <= set(range(low, high + 1)), (pid, param)


def _drawn(pid: str, param: str, level: Level, seeds: int = 300) -> set[Any]:
    return {mint(pid, "en", s, level).params[param] for s in range(seeds)}


def test_hard_lipograms_forbid_only_the_most_frequent_letters() -> None:
    top = set(frequent_letters("en"))
    assert len(top) == TOP_LETTERS
    counts = {c: sum(c in w for w in lexicon("en")) for c in "abcdefghijklmnopqrstuvwxyz"}
    assert min(counts[c] for c in top) >= max(counts[c] for c in set(counts) - top)
    for pid in ("lipogram", "pangrammatic_lipogram"):
        assert _drawn(pid, "forbidden", "hard") == top, pid
        # Medium weights by frequency: the most frequent letter is drawn more than a rare one.
        medium = [mint(pid, "en", s, "medium").params["forbidden"] for s in range(600)]
        assert medium.count(frequent_letters("en")[0]) > medium.count("q"), pid


def test_hard_consonantal_lipograms_forbid_four_frequent_consonants() -> None:
    top = set(frequent_letters("en", consonants_only=True))
    for value in _drawn("consonantal_lipogram", "forbidden", "hard"):
        assert len(value) == 4 and set(value) <= top


@pytest.mark.parametrize(
    ("pid", "param", "final"), [("tautogram", "initial", False), ("homoteleuton", "final", True)]
)
def test_positional_letters_are_usable_and_hard_draws_the_rarest(
    pid: str, param: str, final: bool
) -> None:
    counts = positional_counts("en", final)
    for level in HARDER_LEVELS:
        for letter in _drawn(pid, param, level):
            assert counts[letter] >= MIN_POSITIONAL_WORDS, (level, letter)
    hard = _drawn(pid, param, "hard")
    usable = {c for c, n in counts.items() if n >= MIN_POSITIONAL_WORDS}
    assert len(hard) == TOP_LETTERS
    assert max(counts[c] for c in hard) <= min(counts[c] for c in usable - hard)


def test_vowel_draws_are_the_rarest_sets() -> None:
    assert _drawn("univocalic", "vowel", "hard") == set(rarest_vowel_sets("en", 1, 3))
    assert _drawn("bivocalic", "vowels", "hard") == set(rarest_vowel_sets("en", 2, 3))
    assert _drawn("bivocalic", "vowels", "medium") == set(rarest_vowel_sets("en", 2, 6))


def test_monoconsonantal_draws_have_real_vocabulary() -> None:
    vowels = set("aeiou")
    for level in HARDER_LEVELS:
        for consonant in _drawn("monoconsonantal", "consonant", level):
            words = [w for w in lexicon("en") if set(w) - vowels == {consonant}]
            assert len(words) >= MIN_MONOCONSONANTAL_WORDS, consonant


def test_hard_liponyms_forbid_the_most_frequent_words() -> None:
    assert _drawn("liponym", "forbidden", "hard") == set(FREQUENT_WORDS)


def test_medium_liponyms_forbid_only_curated_everyday_words() -> None:
    common = set(lexicon("en"))
    assert len(set(COMMON_WORDS)) == len(COMMON_WORDS)
    for word in COMMON_WORDS:
        assert word in common, word  # the everyday band
        assert len(word) >= 3 and word.isalpha() and set(word) & set("aeiouy"), word
        assert word not in FREQUENT_WORDS, word
    assert _drawn("liponym", "forbidden", "medium", 600) <= set(COMMON_WORDS)


def _usable_words(pid: str, params: dict[str, Any]) -> int:
    """How many everyday words a row's per-word constraint leaves at these params."""
    vowels = set("aeiou")
    rules: dict[str, Any] = {
        "letter_bank": lambda w: set(w) <= set(params.get("bank", "")),
        "beau_present": lambda w: set(w) <= set(params.get("name", "")),
        "lipogram": lambda w: params.get("forbidden") not in w,
        "pangrammatic_lipogram": lambda w: params.get("forbidden") not in w,
        "consonantal_lipogram": lambda w: not set(w) & set(params.get("forbidden", "")),
        "univocalic": lambda w: set(w) & vowels == {params.get("vowel")},
        "bivocalic": lambda w: set(w) & vowels and set(w) & vowels <= set(params.get("vowels", "")),
        "tautogram": lambda w: w.startswith(str(params.get("initial"))),
        "homoteleuton": lambda w: w.endswith(str(params.get("final"))),
        "liponym": lambda w: w != params.get("forbidden"),
    }
    return sum(1 for w in lexicon("en") if rules[pid](w))


@pytest.mark.parametrize("level", HARDER_LEVELS)
def test_open_per_word_rows_leave_enough_everyday_words(level: Level) -> None:
    """Spec D4: every open row that limits each word's letters draws only settings leaving at
    least `MIN_USABLE_WORDS` everyday words, so its floor is writing, not repetition."""
    rows = ("letter_bank", "beau_present", "lipogram", "pangrammatic_lipogram",
            "consonantal_lipogram", "univocalic", "bivocalic", "tautogram", "homoteleuton",
            "liponym")  # fmt: skip
    for pid in rows:
        assert row_levels()[pid].shape == "open", pid
        least = MIN_BANK_WORDS[level] if pid in ("letter_bank", "beau_present") else None
        for seed in range(300):
            params = mint(pid, "en", seed, level).params
            assert _usable_words(pid, params) >= (least or MIN_USABLE_WORDS), (pid, params)


def test_hard_banks_and_names_leave_twice_the_words() -> None:
    """Ruling R49: hard letter banks and names form at least 40 everyday words, medium 20."""
    assert MIN_BANK_WORDS == {"medium": MIN_USABLE_WORDS, "hard": 2 * MIN_USABLE_WORDS}


def test_abecedarians_above_easy_are_one_line_per_letter() -> None:
    """Ruling R48: a word per letter needs an x word every 26 words, and none is everyday."""
    assert not any(w.startswith("x") for w in lexicon("en"))
    for level in HARDER_LEVELS:
        assert _drawn("abecedarian", "unit", level) == {"line"}, level


@pytest.mark.parametrize(("pid", "param"), [("telestich", "target"), ("double_acrostic", "last")])
def test_no_final_letter_target_needs_a_q(pid: str, param: str) -> None:
    for level in HARDER_LEVELS:
        assert not any("q" in w for w in _drawn(pid, param, level, 600)), level


def test_the_hard_window_admits_ordinary_prose() -> None:
    """At the hard minimum, a known pangram of ordinary words fits, not only a perfect one."""
    low, _ = LEVEL_INT_RANGES["hard"][("pangrammatic_window", "max_length")]
    sphinx = "Sphinx of black quartz, judge my vow"
    assert check("pangrammatic_window", sphinx, lang="en", max_length=low).satisfied


@pytest.mark.parametrize(
    ("pid", "param"), [("acrostic", "target"), ("telestich", "target"), ("belle_absente", "name")]
)
def test_targets_grow_with_the_level(pid: str, param: str) -> None:
    easy, medium, hard = (
        max(len(v) for v in _drawn(pid, param, level, 100)) for level in ("easy", "medium", "hard")
    )
    shortest_hard = min(len(v) for v in _drawn(pid, param, "hard", 100))
    assert easy < medium <= hard and shortest_hard > easy


WORD_PARAMS = {
    ("acrostic", "target"), ("telestich", "target"), ("beau_present", "name"),
    ("belle_absente", "name"), ("letter_bank", "bank"), ("anaphora", "opening"),
    ("epistrophe", "closing"), ("liponym", "forbidden"), ("double_acrostic", "first"),
    ("double_acrostic", "last"),
}  # fmt: skip


@pytest.mark.parametrize("level", ["easy", *HARDER_LEVELS])
def test_word_source_states_the_word_lengths_every_level_draws(level: Level) -> None:
    low, high = LEVEL_WORD_LENGTHS[level]
    assert f":len{low}-{high}:" in word_source("en", level)
    common = set(lexicon("en"))
    for pid, param in WORD_PARAMS:
        if level != "easy" and pid == "liponym":
            assert ("brown-top10" if level == "hard" else "bench-common-words") in word_source(
                "en", level
            )
            continue
        for word in _drawn(pid, param, level, 200):
            assert word in common and low <= len(word) <= high, (level, pid, word)


def test_easy_word_source_is_the_digest_form_with_no_liponym() -> None:
    # R184: the source names the lexicon by digest; easy adds only the word filter, nothing a
    # medium or hard level adds (no liponym suffix).
    low, high = WORD_LENGTHS
    source = word_source("en")
    assert source == word_source("en", "easy")
    assert source.startswith(f"{lexicon_source('en')}:")
    assert source.endswith(f":band<=10:len{low}-{high}:ascii-lower")
    assert "+liponym" not in source


# --- satisfiability (spec D4) ---------------------------------------------------------------


def _witnessed(pid: str, level: Level, seed: int, lang: Lang = "en") -> list[str]:
    """Why the row's witness fails at this draw; empty if it meets checker and floor."""
    instance = mint(pid, lang, seed, level)
    text = witness(instance)
    if text is None:
        return [f"no witness for {instance.params}"]
    report = check(pid, text, lang=lang, **instance.params)
    verdict = length_verdict(text, instance.word_floor, lang)
    problems = [f"{v.rule}: {v.found!r}" for v in report.violations]
    if not report.satisfied and not problems:
        problems.append("unsatisfied")
    if verdict is not None and not verdict.met:
        problems.append(f"{verdict.words} words under {verdict.floor}")
    return [f"{instance.params}: {p}" for p in problems]


#: The languages whose pools the satisfiability claims are checked in (spec D18).
CLAIM_LANGS: tuple[Lang, ...] = ("en", "de")


def _claim_cases() -> list[tuple[str, Lang]]:
    return [(r.procedure_id, lang) for lang in CLAIM_LANGS for r in mintable_pool(lang)[0]]


@pytest.mark.parametrize("level", HARDER_LEVELS)
@pytest.mark.parametrize(
    ("pid", "lang"), _claim_cases(), ids=[f"{p}:{x}" for p, x in _claim_cases()]
)
def test_every_proven_or_constructed_setting_has_a_passing_witness(
    pid: str, lang: Lang, level: Level
) -> None:
    """In each language; a row whose claim fails in a language is excluded there at that level
    (`levels.LEVEL_UNPROVEN`, spec D18), and the table lists exactly those rows."""
    proof = level_proof(pid, level)
    if proof == "unproven":
        pytest.skip("unproven: no witness is claimed")
    problems = [p for seed in WITNESS_SEEDS for p in _witnessed(pid, level, seed, lang)]
    if level_unproven(pid, level, lang):
        assert problems, f"{pid} is shown satisfiable in {lang} at {level}: drop it from the table"
    else:
        assert problems == [], problems[:3]


def test_english_has_no_level_unproven_row() -> None:
    """R188: the English pool at every level is the pool as it was."""
    assert "en" not in LEVEL_UNPROVEN
    for level in LEVELS:
        assert mintable_pool("en", level) == mintable_pool("en")


@pytest.mark.parametrize("level", HARDER_LEVELS)
def test_a_level_unproven_row_is_excluded_at_that_level_with_its_reason(level: Level) -> None:
    rows, excluded = mintable_pool("de", level)
    unproven = LEVEL_UNPROVEN["de"][level]
    assert unproven and not unproven & {r.procedure_id for r in rows}
    reason = f"level_unproven: {level} setting not shown satisfiable in de"
    assert {e.procedure_id for e in excluded if e.reason == reason} == unproven
    easy, _ = mintable_pool("de")
    assert unproven <= {r.procedure_id for r in easy}, "easy has no level claim to fail"
    assert select_rows("constraints", "de", "size", level) == (rows, excluded)


def test_proven_means_a_golden_text_and_unproven_means_no_witness() -> None:
    golden_texts = {c.text for c in met_cases("en") if c.satisfied}
    german_golden = {c.text for c in met_cases("de") if c.satisfied}
    german_pool = {r.procedure_id for r in mintable_pool("de")[0]}
    for pid, entry in row_levels().items():
        for level in HARDER_LEVELS:
            proof = entry.at(level)
            assert proof is not None
            if proof.proof == "proven":
                assert pid in GOLDEN_ROWS, pid
                text = witness(mint(pid, "en", 0, level))
                assert text in golden_texts, pid
                if pid in german_pool and not level_unproven(pid, level, "de"):
                    assert witness(mint(pid, "de", 0, level)) in german_golden, pid
            elif proof.proof == "construction":
                assert pid not in GOLDEN_ROWS, f"{pid}: a golden witness is proven"
            else:
                assert pid not in WITNESSES, f"{pid}: a witnessed row is not unproven"


def test_the_witness_check_catches_a_broken_witness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(WITNESSES, "lipogram", lambda instance: "every letter e")
    assert _witnessed("lipogram", "hard", 0)
    monkeypatch.setitem(WITNESSES, "single_sentence", lambda instance: "Too short.")
    assert any("under" in p for p in _witnessed("single_sentence", "hard", 0))


def test_rows_whose_floor_would_measure_padding_are_shaped() -> None:
    """Review C1/C2: a floor is writing only if there are words to write with and repeats do
    not count as progress. monoconsonantal and tautonym leave fewer than `MIN_USABLE_WORDS`
    everyday words at any draw; the list rows' checkers accept one word repeated, and so do
    the palindrome and alphabetical-sentence checkers (R51)."""
    vowels = set("aeiou")
    for level in HARDER_LEVELS:
        for consonant in _drawn("monoconsonantal", "consonant", level):
            usable = [w for w in lexicon("en") if set(w) - vowels == {consonant}]
            assert len(usable) < MIN_USABLE_WORDS
    doubled = [w for w in lexicon("en") if len(w) % 2 == 0 and w[: len(w) // 2] == w[len(w) // 2 :]]
    assert len(doubled) < MIN_USABLE_WORDS
    assert check("semordnilap", "stops stops stops", lang="en").satisfied
    assert check("word_ladder", "cat cot cat cot", lang="en").satisfied
    assert check("tautonym", "abab cdcd", lang="en").satisfied
    assert check(
        "palindrome", "Did did did eye eye did did did.", lang="en", unit="letter"
    ).satisfied
    assert check("palindrome", "Cat cat cat cat.", lang="en", unit="word").satisfied
    assert check("alphabetical_sentence", "Apple apple apple apple.", lang="en").satisfied
    padded = (
        "monoconsonantal",
        "tautonym",
        "semordnilap",
        "word_ladder",
        "palindrome",
        "alphabetical_sentence",
    )
    for pid in padded:
        assert row_levels()[pid].shape == "shaped", pid
