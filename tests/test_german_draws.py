"""German draws (spec D18, R189-R191): the lexicon, the per-language draw constants and the
witnesses of every German instance the headline suites mint.

English stays as it was (R188). That is proven by the existing snapshot tests, which hash each
English constants function and fail if any moves:
`tests/test_lipograms.py::test_lipogram_text_and_draws_are_pinned_to_their_version`,
`tests/test_length_ladder.py::test_length_text_and_draws_are_pinned_to_their_version`,
`tests/test_chronograms.py::test_chronogram_text_and_draws_are_pinned_to_their_version` and
`tests/test_vigilance.py::test_vigilance_text_and_draws_are_pinned_to_their_version`. The tests
here add the per-language entry points' English case beside them.
"""

import json
import math
import random
import tomllib
from collections.abc import Iterator
from itertools import combinations
from string import ascii_lowercase
from typing import Any

import pytest
from denckring import Lang, check, get, get_pack

from denckring_bench import chronograms, lipograms, mint, vigilance
from denckring_bench.letters import (
    LetterAvoidance,
    expected_hits,
    letter_frequencies,
    letter_frequencies_version,
    table_version,
)
from denckring_bench.levels import Level
from denckring_bench.templates import Ladder, Suite, TurnPart, data_dir

SEEDS = range(1, 21)

#: ß's share in Beutelspacher's table, which `letter_frequencies.de.toml` adds to s (R191).
SHARP_S_SHARE = 0.0031


# --- the template lookup, until the German templates exist ------------------------------------


@pytest.fixture
def german_placeholders(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """German templates arrive in a later task (spec D18, R192). Until then a German draw reads
    its placeholders from the English template, which names the same parameters; the draws and
    the witnesses under test do not read the template's text."""
    real = mint.placeholder_schemas

    def lookup(
        procedure_id: str,
        lang: Lang,
        suite: Suite = "constraints",
        ladder: Ladder = "size",
        part: TurnPart | None = None,
    ) -> tuple[tuple[str, ...], dict[str, Any]]:
        return real(procedure_id, "en" if lang == "de" else lang, suite, ladder, part)

    for module in (mint, lipograms, chronograms, vigilance):
        monkeypatch.setattr(module, "placeholder_schemas", lookup)
    yield


# --- the lexicon (R190) ------------------------------------------------------------------------


def test_the_german_lexicon_is_the_everyday_band_in_ascii_lower_case() -> None:
    words = mint.lexicon("de")
    assert words, "the de-frequency extra is installed"
    assert all(w.isascii() and w.isalpha() and w.islower() for w in words)
    # Band 10 holds 16 883 words, some with an umlaut or ß, which the ASCII filter drops.
    assert 10_000 <= len(words) <= 16_883
    table = get_pack("de").graded_words()
    assert all(table[w] <= mint.WORD_BAND for w in words)


def test_the_german_lexicon_is_named_by_its_digest() -> None:
    assert mint.lexicon_source("de").startswith("graded_words:sha256=")


def test_the_liponym_word_source_is_per_language() -> None:
    assert mint.word_source("en", "medium").endswith("+liponym:bench-common-words")
    assert mint.word_source("en", "hard").endswith("+liponym:brown-top10")
    assert mint.word_source("de", "medium").endswith("+liponym:bench-common-words-de")
    assert mint.word_source("de", "hard").endswith("+liponym:leipzig-top10")
    assert "+liponym" not in mint.word_source("de", "easy")


# --- the letter tables (R191) ------------------------------------------------------------------


def _ranked(table: dict[str, float]) -> str:
    return "".join(sorted(table, key=lambda c: (-table[c], c)))


def test_the_english_letter_sets_are_the_commonest_english_letters_in_order() -> None:
    ranked = _ranked(letter_frequencies("en"))
    assert lipograms.letters_for("en") == lipograms.LETTERS == ranked[:9]
    assert vigilance.bank_letters_for("en") == vigilance.BANK_LETTERS == ranked[:10]


def test_the_german_letter_sets_are_the_commonest_german_letters() -> None:
    """The sets are the table's top nine and ten. Their order is Beutelspacher's own ranking,
    where ß is a letter of its own: with its share added to s (R191), s (0.0758) passes i
    (0.0755), but the sets are the same, and the spec names them in the source's order."""
    table = letter_frequencies("de")
    ranked = _ranked(table)
    assert lipograms.letters_for("de") == "enisratdh"
    assert vigilance.bank_letters_for("de") == "enisratdhu"
    assert set(lipograms.letters_for("de")) == set(ranked[:9])
    assert set(vigilance.bank_letters_for("de")) == set(ranked[:10])
    source = {**table, "s": table["s"] - SHARP_S_SHARE}
    assert lipograms.letters_for("de") == _ranked(source)[:9]
    assert vigilance.bank_letters_for("de") == _ranked(source)[:10]


def test_an_unknown_language_has_no_letter_set() -> None:
    with pytest.raises(ValueError):
        lipograms.letters_for("fr")
    with pytest.raises(ValueError):
        vigilance.bank_letters_for("fr")
    with pytest.raises(ValueError):
        vigilance.univocalic_vowels_for("fr")


def _german_table() -> dict[str, Any]:
    text = data_dir().joinpath("letter_frequencies.de.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)


def test_the_german_table_cites_beutelspacher() -> None:
    table = _german_table()
    assert table["lang"] == "de"
    assert table["source"] == (
        "Albrecht Beutelspacher, Kryptologie, 7. Auflage, Vieweg, 2005, p. 10"
    )
    assert table["year"] == 2005


def test_the_german_frequencies_cover_a_to_z_with_sharp_s_in_s() -> None:
    frequencies = letter_frequencies("de")
    assert sorted(frequencies) == list(ascii_lowercase)
    assert frequencies["s"] == 0.0758 and frequencies["e"] == 0.1740
    # The source's 26 letters sum to 1.0000 with ß apart; ß added to s raises the sum by its
    # share, and the table is not renormalised.
    assert math.fsum(frequencies.values()) == pytest.approx(1 + SHARP_S_SHARE, abs=1e-9)


def test_the_language_tables_have_their_own_versions() -> None:
    english = data_dir().joinpath("letter_frequencies.toml").read_text(encoding="utf-8")
    german = data_dir().joinpath("letter_frequencies.de.toml").read_text(encoding="utf-8")
    assert letter_frequencies_version() == letter_frequencies_version("en")
    assert letter_frequencies_version("en") == table_version(english)
    assert letter_frequencies_version("de") == table_version(german)
    assert letter_frequencies_version("de") != letter_frequencies_version("en")
    assert letter_frequencies() == letter_frequencies("en")


# --- vowels (R191) -----------------------------------------------------------------------------


def _drawable_vowels(lang: Lang) -> tuple[str, ...]:
    pack = get_pack(lang)
    return tuple(sorted(set(pack.vowels()) & set(pack.alphabet())))


def test_the_vowel_samplers_draw_the_vowels_in_the_alphabet() -> None:
    assert _drawable_vowels("en") == tuple(sorted(get_pack("en").vowels())) == tuple("aeiou")
    assert _drawable_vowels("de") == tuple("aeiou")
    for lang in ("en", "de"):
        vowels = set(_drawable_vowels(lang))
        drawn = {mint._vowel(random.Random(s), lang) for s in range(200)}
        pairs = {mint._two_vowels(random.Random(s), lang) for s in range(400)}
        assert drawn == vowels
        assert pairs == {"".join(p) for p in combinations(sorted(vowels), 2)}
        assert set(mint.vowel_set_counts(lang, 2)) == {
            "".join(p) for p in combinations(sorted(vowels), 2)
        }
        assert set("".join(mint.rarest_vowel_sets(lang, 1, 5))) <= vowels
        consonants = set(get_pack(lang).alphabet()) - vowels
        assert set(mint._consonants(lang)) == consonants


def _univocalic_count(vowel: str, lang: Lang) -> int:
    vowels = set("aeiou")
    return sum(1 for w in mint.lexicon(lang) if set(w) & vowels == {vowel})


@pytest.mark.parametrize("lang", ["en", "de"])
def test_the_univocalic_vowels_are_those_leaving_enough_words(lang: Lang) -> None:
    expected = tuple(v for v in "aeiou" if _univocalic_count(v, lang) >= vigilance.MIN_WORDS)
    assert vigilance.univocalic_vowels_for(lang) == expected


def test_the_univocalic_vowels_are_frozen() -> None:
    assert vigilance.univocalic_vowels_for("en") == vigilance.UNIVOCALIC_VOWELS
    assert vigilance.UNIVOCALIC_VOWELS == ("a", "e", "i", "o")
    assert vigilance.univocalic_vowels_for("de") == ("a", "e", "i", "o", "u")


# --- liponym words (R191) ----------------------------------------------------------------------


def test_the_german_frequent_words_are_leipzigs_top_ten() -> None:
    assert mint.frequent_words_for("de") == (
        "der", "die", "und", "in", "den", "von", "zu", "das", "mit", "sich",
    )  # fmt: skip
    assert mint.frequent_words_for("en") == mint.FREQUENT_WORDS
    assert mint.common_words_for("en") == mint.COMMON_WORDS


def test_the_german_common_words_are_everyday_and_not_the_frequent_ones() -> None:
    words = mint.common_words_for("de")
    table = get_pack("de").graded_words()
    assert words
    assert len(set(words)) == len(words)
    for word in words:
        assert len(word) >= 3, word
        assert word == word.lower() and word.isalpha(), word
        assert table.get(word, 99) <= mint.WORD_BAND, word
        assert word not in mint.frequent_words_for("de"), word


def test_a_language_without_a_word_list_cannot_mint_a_liponym() -> None:
    rng = random.Random(1)
    with pytest.raises(mint.Unmintable):
        mint._frequent_word(rng, "fr")
    with pytest.raises(mint.Unmintable):
        mint._common_word(rng, "fr")


def test_the_german_liponym_draws_read_the_german_lists() -> None:
    medium = mint.LEVEL_SAMPLERS["medium"][("liponym", "forbidden")]
    hard = mint.LEVEL_SAMPLERS["hard"][("liponym", "forbidden")]
    assert {medium(random.Random(s), "de") for s in range(300)} <= set(mint.COMMON_WORDS_DE)
    assert {hard(random.Random(s), "de") for s in range(300)} == set(mint.frequent_words_for("de"))


# --- the constants (R193's inputs) -------------------------------------------------------------


def _digest(lang: Lang) -> str:
    return lipograms.lexicon_digest(lang)


def test_the_english_constants_are_the_default_ones() -> None:
    assert lipograms.drawing_constants("en") == lipograms.drawing_constants()
    assert lipograms.length_constants("en") == lipograms.length_constants()
    for ladder in ("size", "length"):
        assert lipograms.ladder_constants(ladder, "en") == lipograms.ladder_constants(ladder)
    assert chronograms.constants("en") == chronograms.constants()
    assert vigilance.constants("en") == vigilance.constants()


def test_the_german_constants_have_the_english_keys_and_the_german_values() -> None:
    pairs = [
        (lipograms.drawing_constants("en"), lipograms.drawing_constants("de")),
        (lipograms.length_constants("en"), lipograms.length_constants("de")),
        (chronograms.constants("en"), chronograms.constants("de")),
        (vigilance.constants("en"), vigilance.constants("de")),
    ]
    for english, german in pairs:
        assert list(german) == list(english)
        assert german["lexicon_sha256"] == {"de": _digest("de")}
        assert english["lexicon_sha256"] == {"en": _digest("en")}
    assert lipograms.drawing_constants("de")["letters"] == "enisratdh"
    assert lipograms.length_constants("de")["letters"] == "enisratdh"
    german = vigilance.constants("de")
    assert german["bank_letters"] == "enisratdhu"
    assert german["univocalic_vowels"] == ["a", "e", "i", "o", "u"]
    json.dumps(german)  # a manifest field


def test_the_english_only_suites_refuse_another_language() -> None:
    """Transforms, turns and positions stay English (R195): their constants take no language,
    so a German run cannot record them by mistake."""
    from denckring_bench import positions, transforms, turns

    for constants in (positions.constants, turns.constants, transforms.drawing_constants):
        with pytest.raises(TypeError):
            constants("de")  # type: ignore[call-arg]


# --- German minting: every draw's witness passes (R191) ----------------------------------------


@pytest.mark.parametrize("size", lipograms.SIZES)
@pytest.mark.usefixtures("german_placeholders")
def test_every_german_lipogram_is_minted_and_proven(size: int) -> None:
    letters = set(lipograms.letters_for("de"))
    for seed in SEEDS:
        instance = lipograms.mint_lipogram(size, "de", seed)
        forbidden = instance.params["forbidden"]
        assert len(forbidden) == size and set(forbidden) <= letters
        assert lipograms.words_left(forbidden, "de") >= lipograms.MIN_WORDS_LEFT


@pytest.mark.parametrize("words", lipograms.LENGTHS)
@pytest.mark.usefixtures("german_placeholders")
def test_every_german_length_lipogram_is_minted_and_proven(words: int) -> None:
    for seed in SEEDS:
        instance = lipograms.mint_length_lipogram(words, "de", seed)
        assert set(instance.params["forbidden"]) <= set(lipograms.letters_for("de"))


@pytest.mark.parametrize("words", chronograms.RUNGS)
@pytest.mark.usefixtures("german_placeholders")
def test_every_german_chronogram_is_minted_and_proven(words: int) -> None:
    for seed in SEEDS:
        instance = chronograms.mint_chronogram(words, "de", seed)
        low, high = chronograms.YEARS
        assert low <= instance.params["year"] <= high


@pytest.mark.parametrize("procedure_id", vigilance.ROWS)
@pytest.mark.usefixtures("german_placeholders")
def test_every_german_vigilance_row_is_minted_and_proven(procedure_id: str) -> None:
    assert "de" in get(procedure_id).meta.languages
    for seed in SEEDS:
        instance = vigilance.mint_vigilance(procedure_id, "de", seed)
        if procedure_id == "univocalic":
            assert instance.params["vowel"] in vigilance.univocalic_vowels_for("de")
        if procedure_id == "letter_bank":
            assert set(instance.params["bank"]) <= set(vigilance.bank_letters_for("de"))
            assert vigilance.usable_bank(instance.params["bank"], "de")


@pytest.mark.parametrize("level", ["easy", "medium", "hard"])
def test_every_hand_sampler_draws_in_german(level: Level) -> None:
    """The constraints suite's level draws (spec D18: every sampler reads the pack or the
    lexicon) on the German rows: each draws without error, and a drawn letter or lexicon word
    is ASCII. A liponym's word is the exception: it comes from a curated list, not the
    lexicon, and the checker is given the word itself."""
    samplers = {**mint.SAMPLERS, **(mint.LEVEL_SAMPLERS[level] if level != "easy" else {})}
    for (procedure_id, param), sampler in sorted(samplers.items()):
        if "de" not in get(procedure_id).meta.languages:
            continue
        for seed in range(5):
            value = sampler(random.Random(f"{seed}:{procedure_id}:{param}"), "de")
            if isinstance(value, str) and procedure_id != "liponym":
                assert value.isascii(), (procedure_id, param, value)


def test_a_german_answers_expected_hits_read_the_german_table() -> None:
    assert expected_hits(1000, "e", "de") == pytest.approx(174.0)
    assert expected_hits(1000, "e") == expected_hits(1000, "e", "en") == pytest.approx(127.02)
    report = check(lipograms.PROCEDURE_ID, "Haus und Hof", lang="de", forbidden="e")
    german = LetterAvoidance.from_answers([(report, "e", 3)], lang="de")
    english = LetterAvoidance.from_answers([(report, "e", 3)])
    assert german.expected_hits == pytest.approx(10 * 0.1740)
    assert english.expected_hits == pytest.approx(10 * 0.12702)
