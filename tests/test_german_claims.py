"""The German templates' claims held to the installed checkers (spec D18, R192).

Every German template that ends on the fold sentence says the checker reads case, ä/a, ö/o,
ü/u and ß/ss alike. Here each such row's checker gives one verdict (`satisfied`, `score` and
the violation rules) to a text and to the same text with one of those letters swapped for its
fold partner, at the row's seed-1 draw, on short texts that hold the letter where the row
reads it. A row whose checker does not fold carries no fold sentence (rulings in
`.superpowers/sdd/2026-10-17-german/task-3-report.md`). The liponym, prisoners and chronogram
templates make claims of their own, held below.
"""

import string
from collections.abc import Iterator
from typing import Any

import pytest
from denckring import Report, check

from denckring_bench.chronograms import PROCEDURE_ID as CHRONOGRAM_ROW
from denckring_bench.levels import count_words
from denckring_bench.lipograms import LENGTHS, SIZES, mint_length_lipogram, mint_lipogram
from denckring_bench.lipograms import PROCEDURE_ID as LIPOGRAM_ROW
from denckring_bench.mint import mint
from denckring_bench.templates import (
    chronogram_templates,
    lipogram_length_templates,
    lipogram_templates,
    templates,
)

#: The fold sentence (spec D18; `tests/test_german_prompts.py` holds every German template that
#: names case to it).
FOLD = (
    "Groß- und Kleinschreibung spielen keine Rolle; ä zählt als a, ö als o, ü als u und ß als ss."
)

#: Each base letter and the letter the fold reads as it.
UMLAUTS = {"a": "ä", "o": "ö", "u": "ü"}

_ALPHABET = string.ascii_lowercase


def _alphabet_lines(letters: str, extra: str) -> str:
    """One line per letter of `letters`: the alphabet less that letter, then `extra` where it
    holds no such letter."""
    return "\n".join(
        "".join(c for c in _ALPHABET if c != letter) + ("" if letter in extra else extra)
        for letter in letters
    )


def _serial(start: str) -> str:
    i = _ALPHABET.index(start)
    return _alphabet_lines(_ALPHABET[i:] + _ALPHABET[:i], " Fluss")


#: Per constraints row whose German template ends on the fold: texts built for its seed-1 draw
#: (`mint(pid, "de", 1)`), each holding a, o, u or "ss" where the row reads letters.
TEXTS: dict[str, list[str]] = {
    "abecedarian": [
        "Bass\nClou\nDach\nEsse\nFass\nGans\nHaus\nIgel\nJass\nKuss\nLass\nMoos\nNuss\n"
        "Ofen\nPass\nQuark\nRoss\nSass\nTuss\nUhu\nVase\nWass\nXaver\nYak\nZoo\nAsse"
    ],
    "acrostic": ["Kuss\nLass\nAusser\nRoss\nTuss\nEssen\nXaver\nTau"],
    "beau_present": ["Mama mag arge Ramme", "Otto muss"],
    "belle_absente": [_alphabet_lines("legt", " muss")],
    "bivocalic": ["Anna hat Brot, Otto hat Moos, das Ross lag da.", "Nur Kuss"],
    "consonantal_lipogram": ["Otto sass unter Rosen, Anna lag dort."],
    "double_acrostic": ["Mutig lief\nIn Saal\nEin Pony\nNach Rosse\nEin Ruhr"],
    "eodermdrome": ["abcuoda", "assbla", "Otto"],
    "heterogram": ["Fuchs Bart Lage", "Kuss", "Ozon", "Uhu", "Fuchs, Bart, Lego"],
    "homoteleuton": ["Aber der Bauer war Ober", "Fuss"],
    "letter_bank": ["Schuld, Schuss", "Schuld, Schuss, Schall, Hof"],
    "lipogram": ["Otto sass am Fluss", "Acht Clowns"],
    "monoconsonantal": ["Otto tat Tau", "Otto muss"],
    "palindrome": ["Anna liebt Otto, Otto liebt Anna.", "Kuss Fluss Kuss"],
    "pangram": ["Victor jagt zwolf Boxkampfer quer uber den grossen Sylter Deich"],
    "pangrammatic_lipogram": ["abcdefghijklmnopqstuvwxyz muss"],
    "pangrammatic_window": ["Jakob, der quirlige Boxer, wandert typisch frech vom Zoo zum Fluss."],
    "serial_lipogram": [_serial("y")],
    "supervocalic": ["Ratsel bloss im Duft"],
    "tautogram": ["Kalte Kosaken kussen Kassen"],
    "telestich": ["Ball Oma Gnu Hof Rosse"],
    "univocalic": ["Otto bot Moos, so oft dort", "Otto muss", "Anna sass da"],
}

#: `word_ladder` looks each word up in its lexicon, so a swapped letter must leave a word: each
#: pair is a text and its fold twin, both of real words.
WORD_LADDER_PAIRS: list[tuple[str, str]] = [
    ("Mutter Butter", "Mütter Butter"),
    ("Mutter Mutter", "Mütter Mutter"),
    ("Bar Bar", "Bar Bär"),
    ("Bogen Bogen", "Bogen Bögen"),
    ("Masse Masse", "Masse Maße"),
    ("Hund Mund", "HUND MUND"),
    ("Hund Mund", "hund mund"),
]

#: The lipogram suite's rows, each with its seed-1 draw: every size rung and the length
#: ladder's first rung.
SUITE_TEXT = "Otto sass unter Rosen, Anna lag dort, Ruhe und Fuss."


def _suite_draws() -> list[tuple[str, dict[str, Any]]]:
    draws = [(f"size{size}", mint_lipogram(size, "de", 1).params) for size in SIZES]
    return [*draws, ("length", mint_length_lipogram(LENGTHS[0], "de", 1).params)]


def _fold_rows() -> list[str]:
    return sorted(pid for pid, text in templates("de").items() if FOLD in text)


def _swap(char: str, replacement: str) -> str:
    return replacement.upper() if char.isupper() else replacement


def fold_twins(text: str) -> Iterator[tuple[str, str]]:
    """Every fold twin of `text`, named: each a, o or u swapped for its umlaut alone and all at
    once, each "ss" for ß alone and all at once, and the text in lower and in upper case."""
    lower = text.lower()
    for base, umlaut in UMLAUTS.items():
        found = [i for i, c in enumerate(lower) if c == base]
        for i in found:
            yield f"{base}@{i}", text[:i] + _swap(text[i], umlaut) + text[i + 1 :]
        if found:
            yield f"{base}*", "".join(_swap(c, umlaut) if c.lower() == base else c for c in text)
    found = [i for i in range(len(lower)) if lower.startswith("ss", i)]
    for i in found:
        yield f"ss@{i}", text[:i] + "ß" + text[i + 2 :]
    if found:
        yield "ss*", text.replace("ss", "ß")
    yield "lower", text.lower()
    yield "upper", text.upper()


def _verdict(report: Report) -> tuple[bool, float, list[str]]:
    return report.satisfied, report.score, sorted({v.rule for v in report.violations})


def fold_breaks(pid: str, params: dict[str, Any], pairs: list[tuple[str, str]]) -> list[str]:
    """The pairs the row's checker gives different verdicts, each with both verdicts."""
    out = []
    for text, twin in pairs:
        one = _verdict(check(pid, text, lang="de", **params))
        other = _verdict(check(pid, twin, lang="de", **params))
        if one != other:
            out.append(f"{text!r} {one} / {twin!r} {other}")
    return out


def _pairs(texts: list[str]) -> list[tuple[str, str]]:
    return [(text, twin) for text in texts for _, twin in fold_twins(text)]


def test_every_fold_row_is_tested() -> None:
    assert set(TEXTS) | {"word_ladder"} == set(_fold_rows())


@pytest.mark.parametrize("pid", sorted(TEXTS))
def test_the_texts_hold_every_letter_the_fold_names(pid: str) -> None:
    """Each row's texts give twins of each kind, so no claim goes untested."""
    kinds = {name.split("@")[0].rstrip("*") for text in TEXTS[pid] for name, _ in fold_twins(text)}
    assert kinds == {"a", "o", "u", "ss", "lower", "upper"}, pid


@pytest.mark.parametrize("pid", sorted(TEXTS))
def test_every_fold_row_reads_a_text_and_its_fold_twin_alike(pid: str) -> None:
    params = mint(pid, "de", 1).params
    assert not fold_breaks(pid, params, _pairs(TEXTS[pid])), pid


def test_the_word_ladder_reads_a_text_and_its_fold_twin_alike() -> None:
    assert not fold_breaks("word_ladder", mint("word_ladder", "de", 1).params, WORD_LADDER_PAIRS)
    kinds = "".join(twin for _, twin in WORD_LADDER_PAIRS)
    assert all(letter in kinds for letter in ("ä", "ö", "ü", "ß", "HUND"))


@pytest.mark.parametrize(
    "table", [lipogram_templates, lipogram_length_templates], ids=["size", "length"]
)
def test_the_lipogram_suite_templates_state_the_fold(table: Any) -> None:
    assert table("de")[LIPOGRAM_ROW].endswith(FOLD)


@pytest.mark.parametrize(("rung", "params"), _suite_draws(), ids=[r for r, _ in _suite_draws()])
def test_the_lipogram_suite_reads_a_text_and_its_fold_twin_alike(
    rung: str, params: dict[str, Any]
) -> None:
    assert not fold_breaks(LIPOGRAM_ROW, params, _pairs([SUITE_TEXT])), rung


def test_the_fold_check_names_a_row_that_counts_eszett_as_one_letter() -> None:
    """Red-proof, and the ruling it holds: the snowball rows count ß as one letter, not as "ss",
    so their German templates carry no fold sentence."""
    params = {"start": 2, "step": 2}
    broken = fold_breaks("snowball", params, _pairs(["Da muss Russen Schlosse"]))
    assert broken and all("ß" in line for line in broken)
    assert check("snowball", "Da muß", lang="de", **params).violations[0].expected == "4 letters"
    for pid in ("snowball", "reverse_snowball"):
        assert FOLD not in templates("de")[pid], pid
        assert "Groß- und Kleinschreibung" not in templates("de")[pid], pid
    reverse = {"start": 7, "step": -2}
    assert fold_breaks("reverse_snowball", reverse, _pairs(["Schloss Fluss Mus O"]))


#: Rows whose parameter is itself a letter, with the parameter set on a letter the fold reads
#: (a, o, u or s), not the seed-1 draw: a text spelling it with ä, ö, ü or ß, the same text with
#: the base letters, and whether the row is satisfied by both.
PARAMETER_FOLDS: list[tuple[str, dict[str, Any], str, str, bool]] = [
    ("tautogram", {"initial": "a"}, "Äpfel aßen Affen", "Apfel assen Affen", True),
    ("tautogram", {"initial": "o"}, "Öfen offen Ofen", "Ofen offen Ofen", True),
    ("tautogram", {"initial": "u"}, "Über uns Ufer", "Uber uns Ufer", True),
    ("homoteleuton", {"final": "s"}, "Fuß muss Fass", "Fuss muss Fass", True),
    ("lipogram", {"forbidden": "a"}, "Äpfel", "Apfel", False),
    ("lipogram", {"forbidden": "o"}, "Öl", "Ol", False),
    ("lipogram", {"forbidden": "u"}, "Über", "Uber", False),
    ("lipogram", {"forbidden": "s"}, "Fuß", "Fuss", False),
    ("monoconsonantal", {"consonant": "s"}, "Soße Asse", "Sosse Asse", True),
]


@pytest.mark.parametrize(
    ("pid", "params", "text", "base", "satisfied"),
    PARAMETER_FOLDS,
    ids=[f"{p}-{next(iter(q.values()))}" for p, q, *_ in PARAMETER_FOLDS],
)
def test_a_letter_parameter_reads_the_umlaut_or_eszett_as_its_base(
    pid: str, params: dict[str, Any], text: str, base: str, satisfied: bool
) -> None:
    assert templates("de")[pid].endswith(FOLD), pid
    one = check(pid, text, lang="de", **params)
    assert _verdict(one) == _verdict(check(pid, base, lang="de", **params)), (pid, text)
    assert one.satisfied is satisfied, (pid, text)


def test_eszett_is_a_consonant_s_and_not_another() -> None:
    """Against another consonant, ß fails as the s it folds to."""
    report = check("monoconsonantal", "Soße", lang="de", consonant="t")
    assert {v.rule for v in report.violations} == {"foreign_consonant"}
    assert not check("homoteleuton", "Fuß muss", lang="de", final="t").satisfied


# --- the other claims -------------------------------------------------------------------------


def test_the_liponym_refuses_its_word_capitalised() -> None:
    """The template says "auch nicht großgeschrieben": "Der" is the forbidden "der"."""
    assert "auch nicht großgeschrieben" in templates("de")["liponym"]
    for text in ("Der Hund", "der Hund", "DER Hund"):
        report = check("liponym", text, lang="de", forbidden="der")
        assert not report.satisfied and report.violations[0].rule == "forbidden_word", text
    assert check("liponym", "Hund", lang="de", forbidden="der").satisfied


#: The letters the German prisoners template does not name, which stay within the x-height.
SHORT_LETTERS = "aceimnorsuvwxz"


def test_the_prisoners_constraint_fails_each_umlaut_and_eszett() -> None:
    assert "ä, ö, ü und ß" in templates("de")["prisoners_constraint"]
    for letter in "äöüßÄÖÜ":
        report = check("prisoners_constraint", f"x{letter}x", lang="de")
        assert {v.rule for v in report.violations} == {"tall_or_deep_letter"}, letter


def test_the_prisoners_constraint_passes_each_short_letter() -> None:
    for letter in SHORT_LETTERS:
        assert check("prisoners_constraint", letter, lang="de").satisfied, letter
    named = templates("de")["prisoners_constraint"].split("vermeide ", 1)[1]
    assert not any(f"{letter}," in named or f" {letter} " in named for letter in SHORT_LETTERS)


def test_the_chronogram_adds_nothing_for_an_umlaut_or_eszett() -> None:
    """The template says "Ä, ö, ü und ß enthalten keinen dieser Buchstaben"."""
    assert (
        "Ä, ö, ü und ß enthalten keinen dieser Buchstaben"
        in chronogram_templates("de")[CHRONOGRAM_ROW]
    )
    for letter in "äöüßÄÖÜ":
        report = check(CHRONOGRAM_ROW, f"ab{letter}ab", lang="de", year=1)
        assert report.metrics["total"] == 0, letter
    assert check(CHRONOGRAM_ROW, "Mäßig", lang="de", year=1001).satisfied


def test_the_chronogram_adds_never_subtracts_and_digits_count_nothing_in_german() -> None:
    """The template says "Ziehe nie ab, „iv“ zählt also 6" and "Ziffern zählen weder zur Summe
    noch zu den Wörtern"."""
    text = chronogram_templates("de")[CHRONOGRAM_ROW]
    assert "„iv“ zählt also 6" in text and "Ziffern zählen weder zur Summe" in text
    assert check(CHRONOGRAM_ROW, "iv", lang="de", year=6).satisfied
    assert check(CHRONOGRAM_ROW, "2026 MMXXVI", lang="de", year=2026).satisfied
    assert count_words("ab 2026 cd", "de") == 2
