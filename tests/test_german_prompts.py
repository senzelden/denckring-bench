"""German text, rendering and per-language versions (spec D18, R192, R193).

English stays as it was (R188), apart from the versions later rulings bumped:
`test_the_english_suite_fields_are_unchanged` holds the manifest fields of the five headline
suites' English runs to the dicts `suite_fields` returned before German text existed (bench
54c4fdf), with prompt template version "6" (R202) and the current levels version.
Each German version is pinned here to the hash of its German inputs,
and each German suite has its own snapshot, `tests/data/<suite>-snapshot.de.json`. Regenerate
the snapshots after a deliberate change, with the German version bumped first (`write` refuses
new content under a recorded version, so the history only grows):
`uv run python -c "import test_german_prompts as t; t.write_snapshots()"` from `tests/`.
"""

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import versioned_snapshot
from denckring import Lang, Report, Violation, describe

from denckring_bench import __version__, chronograms, letters, lipograms, prompts, vigilance
from denckring_bench.levels import LengthVerdict, Level
from denckring_bench.mint import Instance, mint, mintable_pool
from denckring_bench.prompts import (
    _CEILING_FEEDBACK,
    _FEEDBACK,
    _FEEDBACK_MODES,
    _FENCE_INSTRUCTION,
    _FORMAT_FEEDBACK,
    _WORD_FLOOR,
    is_feedback,
    render_feedback,
    render_format_feedback,
    render_prompt,
)
from denckring_bench.run import suite_fields
from denckring_bench.templates import (
    VALUE_FORMS,
    Ladder,
    Suite,
    chronogram_template_path,
    chronogram_templates,
    data_dir,
    format_specs,
    lipogram_length_template_path,
    lipogram_length_templates,
    lipogram_templates,
    positions_templates,
    render_hint,
    show_letters,
    template_path,
    templates,
    transform_templates,
    turn_templates,
)

#: The fold sentence every German template that names letters ends on (spec D18, R192).
FOLD = (
    "Groß- und Kleinschreibung spielen keine Rolle; ä zählt als a, ö als o, ü als u und ß als ss."
)

_LEVELS_VERSION = "ce11a581f29a624157eb0da22b3864409198857948faa345b4f3ce00155413f8"
_TAXONOMY_VERSION = "d8fda4a3031b01e6"
_GRADED = "graded_words:sha256=d6ea856887a70cab3a9a91ddc3ecd1999cc2957f8fe2f278fae4a4a9d49e2147"
_LEXICON_EN = {"en": "a622a993584fe0eb80fc73375294e3b484e6db89bcf12bfce60550124a450f05"}
_LETTER_FREQUENCIES_EN = "2be447520ff0ed52"

_UNSET: dict[str, Any] = {
    "feedback_template_version": None,
    "feedback_mode": None,
    "feedback_mode_template_version": None,
    "compose": None,
    "composition_version": None,
    "composite_template_version": None,
    "transform_template_version": None,
    "lipogram_template_version": None,
    "lipogram_constants": None,
    "letter_frequencies_version": None,
    "ladder": None,
    "lipogram_length_template_version": None,
    "chronogram_template_version": None,
    "chronogram_constants": None,
    "vigilance_template_version": None,
    "vigilance_constants": None,
    "turns_template_version": None,
    "turns_constants": None,
    "positions_template_version": None,
    "positions_constants": None,
}


def _fields(**set_: Any) -> dict[str, Any]:
    return {
        "bench_version": __version__,
        "levels_version": _LEVELS_VERSION,
        "prompt_template_version": "6",
        "taxonomy_version": _TAXONOMY_VERSION,
        **_UNSET,
        **set_,
    }


_LIPOGRAM_CONSTANTS_EN: dict[str, Any] = {
    "lexicon_sha256": _LEXICON_EN,
    "procedure_id": "consonantal_lipogram",
    "sizes": [1, 2, 3, 4],
    "letters": "etaoinshr",
    "min_words_left": 250,
    "lipogram_words": 150,
    "max_attempts": 100,
    "word_band": 10,
}

#: The five headline suites' English `suite_fields` (minted, single-row, no repair), as
#: returned at bench 54c4fdf, before any German text existed.
ENGLISH_FIELDS: dict[tuple[Suite, Level, Ladder], dict[str, Any]] = {
    ("constraints", "hard", "size"): _fields(
        word_floor=300,
        word_source=f"{_GRADED}:band<=10:len4-12:ascii-lower+liponym:brown-top10",
        suite=None,
    ),
    ("lipograms", "easy", "size"): _fields(
        word_floor=150,
        word_source=f"{_GRADED}:band<=10:len1-1000:ascii-lower",
        suite="lipograms",
        lipogram_template_version="3",
        lipogram_constants=_LIPOGRAM_CONSTANTS_EN,
        letter_frequencies_version=_LETTER_FREQUENCIES_EN,
        ladder="size",
    ),
    ("lipograms", "easy", "length"): _fields(
        word_floor=None,
        word_source=f"{_GRADED}:band<=10:len1-1000:ascii-lower",
        suite="lipograms",
        lipogram_template_version="3",
        lipogram_constants={
            **_LIPOGRAM_CONSTANTS_EN,
            "lengths": [75, 150, 300, 600],
            "length_set_size": 2,
            "ceiling_tenths": 11,
        },
        letter_frequencies_version=_LETTER_FREQUENCIES_EN,
        ladder="length",
        lipogram_length_template_version="1",
    ),
    ("chronogram", "easy", "size"): _fields(
        word_floor=None,
        word_source=f"{_GRADED}:band<=10:len1-1000:ascii-lower",
        suite="chronogram",
        chronogram_template_version="1",
        chronogram_constants={
            "lexicon_sha256": _LEXICON_EN,
            "procedure_id": "chronogram",
            "rungs": [100, 150],
            "years": [1000, 3000],
            "roman": {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000},
            "max_attempts": 100,
            "word_band": 10,
        },
    ),
    ("vigilance", "easy", "size"): _fields(
        word_floor=150,
        word_source=f"{_GRADED}:band<=10:len1-1000:ascii-lower",
        suite="vigilance",
        letter_frequencies_version=_LETTER_FREQUENCIES_EN,
        vigilance_template_version="2",
        vigilance_constants={
            "lexicon_sha256": _LEXICON_EN,
            "rows": [
                "univocalic",
                "bivocalic",
                "letter_bank",
                "prisoners_constraint",
                "tautogram",
                "serial_lipogram",
            ],
            "vigilance_words": 150,
            "unfloored": ["serial_lipogram"],
            "univocalic_vowels": ["a", "e", "i", "o"],
            "bank_letters": "etaoinshrd",
            "bank_sizes": [8, 10],
            "min_words": 100,
            "narrowed": ["univocalic", "letter_bank", "tautogram"],
            "tautogram_initials": "letters starting at least min_words lexicon words",
            "max_attempts": 100,
            "letter_rows": {
                "univocalic": "foreign_vowel",
                "bivocalic": "foreign_vowel",
                "letter_bank": "letter_outside_bank",
                "prisoners_constraint": "tall_or_deep_letter",
            },
            "word_band": 10,
        },
    ),
}


def _suite_fields(
    suite: Suite, level: Level, ladder: Ladder, lang: Any = "en", **settings: Any
) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "compose": 1,
        "repair_rounds": 0,
        "feedback": "located",
        "origin": "minted",
        **settings,
    }
    return suite_fields(suite=suite, lang=lang, level=level, ladder=ladder, **arguments)


@pytest.mark.parametrize(("suite", "level", "ladder"), list(ENGLISH_FIELDS))
def test_the_english_suite_fields_are_unchanged(suite: Suite, level: Level, ladder: Ladder) -> None:
    assert _suite_fields(suite, level, ladder) == ENGLISH_FIELDS[(suite, level, ladder)]


def test_the_english_repair_fields_are_unchanged() -> None:
    fields = _suite_fields("constraints", "hard", "size", repair_rounds=2, feedback="count")
    assert (
        fields["feedback_template_version"],
        fields["feedback_mode"],
        fields["feedback_mode_template_version"],
    ) == ("5", "count", "1")


def german_sentinels(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Set each German version entry to its own sentinel, so a field that recorded the English
    entry (or another suite's) fails; returns each manifest field and its sentinel."""
    sentinels = {}
    for name, (versions, _) in VERSIONS.items():
        monkeypatch.setitem(versions, "de", f"de-{name}-sentinel")
        sentinels[f"{name}_template_version"] = f"de-{name}-sentinel"
    return sentinels


@pytest.mark.parametrize(("suite", "level", "ladder"), list(ENGLISH_FIELDS))
def test_the_german_suite_fields_record_the_german_versions_and_constants(
    suite: Suite, level: Level, ladder: Ladder, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinels = german_sentinels(monkeypatch)
    german = _suite_fields(suite, level, ladder, lang="de")
    english = ENGLISH_FIELDS[(suite, level, ladder)]
    assert set(german) == set(english)
    assert german["prompt_template_version"] == sentinels["prompt_template_version"]
    for name in (
        "lipogram_template_version",
        "lipogram_length_template_version",
        "chronogram_template_version",
        "vigilance_template_version",
    ):
        assert german[name] == (None if english[name] is None else sentinels[name]), name
    frequencies = english["letter_frequencies_version"]
    assert german["letter_frequencies_version"] == (
        None if frequencies is None else letters.letter_frequencies_version("de")
    )
    assert letters.letter_frequencies_version("de") != letters.letter_frequencies_version("en")
    constants = {
        "lipogram_constants": lipograms.ladder_constants(ladder, "de"),
        "chronogram_constants": chronograms.constants("de"),
        "vigilance_constants": vigilance.constants("de"),
    }
    for name, value in constants.items():
        assert german[name] == (None if english[name] is None else value), name


def test_the_german_repair_fields_record_the_german_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinels = german_sentinels(monkeypatch)
    fields = _suite_fields("constraints", "hard", "size", "de", repair_rounds=2, feedback="blind")
    for name in ("feedback_template_version", "feedback_mode_template_version"):
        assert fields[name] == sentinels[name], name


def test_a_language_with_no_text_has_no_version() -> None:
    with pytest.raises(ValueError, match="'fr'"):
        _suite_fields("constraints", "easy", "size", lang="fr")


# --- the per-language versions (R193) ----------------------------------------------------------

VERSIONS: dict[str, tuple[dict[Lang, str], str]] = {
    "prompt": (prompts.PROMPT_TEMPLATE_VERSIONS, prompts.PROMPT_TEMPLATE_VERSION),
    "feedback": (prompts.FEEDBACK_TEMPLATE_VERSIONS, prompts.FEEDBACK_TEMPLATE_VERSION),
    "feedback_mode": (
        prompts.FEEDBACK_MODE_TEMPLATE_VERSIONS,
        prompts.FEEDBACK_MODE_TEMPLATE_VERSION,
    ),
    "lipogram": (prompts.LIPOGRAM_TEMPLATE_VERSIONS, prompts.LIPOGRAM_TEMPLATE_VERSION),
    "lipogram_length": (
        prompts.LIPOGRAM_LENGTH_TEMPLATE_VERSIONS,
        prompts.LIPOGRAM_LENGTH_TEMPLATE_VERSION,
    ),
    "chronogram": (prompts.CHRONOGRAM_TEMPLATE_VERSIONS, prompts.CHRONOGRAM_TEMPLATE_VERSION),
    "vigilance": (prompts.VIGILANCE_TEMPLATE_VERSIONS, prompts.VIGILANCE_TEMPLATE_VERSION),
}


@pytest.mark.parametrize("name", list(VERSIONS))
def test_each_version_has_the_english_constant_and_a_german_entry(name: str) -> None:
    versions, english = VERSIONS[name]
    assert versions == {"en": english, "de": versions["de"]}


def _hash(inputs: Mapping[str, Any]) -> str:
    """SHA-256 of the inputs' canonical JSON; a file is given by its text."""
    canonical = json.dumps(inputs, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _text(path: Any) -> str:
    text: str = path.read_text(encoding="utf-8")
    return text


def _prompt_inputs() -> str:
    return _hash(
        {
            "templates": _text(template_path("de")),
            "fence": _FENCE_INSTRUCTION["de"],
            "floor": _WORD_FLOOR["de"],
            "forms": VALUE_FORMS["de"],
        }
    )


def _feedback_inputs() -> str:
    return _hash(
        {
            "feedback": _FEEDBACK["de"],
            "format": _FORMAT_FEEDBACK["de"],
            "fence": _FENCE_INSTRUCTION["de"],
        }
    )


def _feedback_mode_inputs() -> str:
    return _hash({"modes": _FEEDBACK_MODES["de"], "fence": _FENCE_INSTRUCTION["de"]})


def _letters() -> list[str]:
    return [show_letters("r", "de"), show_letters("ab", "de")]


def _lipogram_inputs() -> str:
    return _hash(
        {
            "template": _text(data_dir().joinpath("lipograms.de.toml")),
            "letters": _letters(),
            "fence": _FENCE_INSTRUCTION["de"],
            "constants": lipograms.drawing_constants("de"),
        }
    )


def _length_inputs() -> str:
    return _hash(
        {
            "template": _text(lipogram_length_template_path("de")),
            "letters": _letters(),
            "ceiling": _CEILING_FEEDBACK["de"],
            "fence": _FENCE_INSTRUCTION["de"],
            "constants": lipograms.length_constants("de"),
        }
    )


def _chronogram_inputs() -> str:
    return _hash(
        {
            "template": _text(chronogram_template_path("de")),
            "fence": _FENCE_INSTRUCTION["de"],
            "constants": chronograms.constants("de"),
        }
    )


def _vigilance_inputs() -> str:
    return _hash(
        {
            "templates": {pid: templates("de")[pid] for pid in vigilance.ROWS},
            "forms": VALUE_FORMS["de"],
            "floor": _WORD_FLOOR["de"],
            "fence": _FENCE_INSTRUCTION["de"],
            "constants": vigilance.constants("de"),
        }
    )


#: Each German version, the hash of its German inputs and that hash as pinned. A change to any
#: input fails here: bump the version's German entry, update the pin, and append its snapshot.
GERMAN_PINS: dict[str, tuple[Callable[[], str], str]] = {
    "prompt": (
        _prompt_inputs,
        "9062e20cd31f0cffe22499e2d86b6a98956ed0cf9cc8e82cb089eb0a375b1cee",
    ),
    "feedback": (
        _feedback_inputs,
        "6eab39dd751f56dad88b1659934040b8da6fc8360e7deb4d1b9bb30ec24266ba",
    ),
    "feedback_mode": (
        _feedback_mode_inputs,
        "3b11891c7d6815343f89ee09d4091b7ab8ba7cdab72375c48f22dcf5e548f2b5",
    ),
    "lipogram": (
        _lipogram_inputs,
        "4b74f2eb8d15a252c3316c02091e49ef22a9bba8e3fcef258e9e017704695179",
    ),
    "lipogram_length": (
        _length_inputs,
        "d0c596d55c38efd4afc8880c1f696b2bdeba7a2ab83fbffb3bba110ccfb7a6cb",
    ),
    "chronogram": (
        _chronogram_inputs,
        "024498d701774675eec53db905c75bfda2a592e8429688e2c1c7463d90c26cb9",
    ),
    "vigilance": (
        _vigilance_inputs,
        "9544fad0cc4c33addf64769d935929854326b450b3d1cab796e1e5c685722d97",
    ),
}


#: A German version above "1": "2" for the prompt pool, supervocalic asks for letters that
#: need not be a real word (R202).
#: Its version "1" hash was db6e68b139fc3c8c1e7d84cb7b1e85b165206679077763a6de259ad96585a9a4.
GERMAN_VERSIONS = {"prompt": "2"}


@pytest.mark.parametrize("name", list(GERMAN_PINS))
def test_each_german_version_is_pinned_to_its_german_inputs(name: str) -> None:
    inputs, pinned = GERMAN_PINS[name]
    versions, _ = VERSIONS[name]
    assert (versions["de"], inputs()) == (GERMAN_VERSIONS.get(name, "1"), pinned), (
        f"the German {name} text or draws changed: bump the German version and append"
    )


# --- value forms (R192) ------------------------------------------------------------------------


def _all_templates(lang: Lang) -> list[tuple[str, str]]:
    """Every packaged template in `lang`, as (procedure id, text)."""
    tables = [
        templates(lang),
        transform_templates(lang),
        lipogram_templates(lang),
        lipogram_length_templates(lang),
        chronogram_templates(lang),
        positions_templates(lang),
    ]
    out = [(pid, text) for table in tables for pid, text in table.items()]
    out += [(pid, text) for pid, parts in turn_templates(lang).items() for text in parts.values()]
    return out


@pytest.mark.parametrize("lang", ["en", "de"])
def test_every_format_spec_names_a_form_of_every_value(lang: Lang) -> None:
    """A spec on a placeholder names a form its parameter has for each value it can take, and
    a parameter with forms is never rendered raw."""
    for pid, text in _all_templates(lang):
        for name, spec in format_specs(text):
            by_value = VALUE_FORMS.get(lang, {}).get(name)
            if by_value is None:
                assert not spec, f"{pid}: {{{name}:{spec}}} names a form {name} lacks in {lang}"
                continue
            enum = describe(pid).params["properties"][name]["enum"]
            for value in enum:
                assert spec in by_value.get(value, {}), f"{pid}: {name}={value} lacks {spec!r}"


def test_english_has_no_forms() -> None:
    assert "en" not in VALUE_FORMS
    assert all(not spec for _, text in _all_templates("en") for _, spec in format_specs(text))


def test_a_german_unit_reads_in_its_forms() -> None:
    hint = render_hint("acrostic", "de", {"target": "haus", "unit": "word"})
    assert "genau ein Wort" in hint and "die Wörter" in hint
    lines = render_hint("telestich", "de", {"target": "haus", "unit": "line"})
    assert "genau eine Zeile" in lines and "die Zeilen" in lines
    assert "Buchstabe für Buchstabe" in render_hint("palindrome", "de", {"unit": "letter"})
    assert "einen Absatz" in render_hint("serial_lipogram", "de", {"start": "c"})


def test_an_unknown_form_is_refused() -> None:
    from denckring_bench.templates import _Forms

    forms = _Forms(VALUE_FORMS["de"]["unit"]["word"])
    assert f"{forms:pl}" == "Wörter" and f"{forms}" == "Wort"
    with pytest.raises(ValueError, match="'gen'"):
        format(forms, "gen")


# --- letters (R192) ----------------------------------------------------------------------------


def test_german_letters_are_named_in_german_quotes() -> None:
    assert show_letters("r", "de") == "den Buchstaben „r“"
    assert show_letters("et", "de") == "einen der Buchstaben „e“, „t“"
    assert show_letters("r") == show_letters("r", "en") == 'the letter "r"'
    with pytest.raises(ValueError, match="'fr'"):
        show_letters("r", "fr")


def test_a_german_lipogram_prompt_names_its_letters_and_floor_in_german() -> None:
    instance = lipograms.mint_lipogram(2, "de", 1)
    prompt = render_prompt(instance)
    assert show_letters(instance.params["forbidden"], "de") in prompt
    assert prompt.startswith("Schreibe einen Text von mindestens 150 Wörtern")
    assert prompt.endswith(FOLD + "\n\n" + _FENCE_INSTRUCTION["de"])


# --- the template files (R192) -----------------------------------------------------------------


def _english_pool_rows_in_german() -> list[str]:
    from denckring import get

    rows, _ = mintable_pool("en")
    return sorted(r.procedure_id for r in rows if "de" in get(r.procedure_id).meta.languages)


def test_the_german_pool_is_every_english_pool_row_that_declares_german() -> None:
    rows, _ = mintable_pool("de")
    german = sorted(r.procedure_id for r in rows)
    assert german == _english_pool_rows_in_german() == sorted(templates("de"))
    assert len(german) == 36


def test_every_german_template_that_names_case_states_the_whole_fold() -> None:
    for pid, text in _all_templates("de"):
        if "Groß- und Kleinschreibung" in text:
            assert text.endswith(FOLD), pid
    for table in (lipogram_templates, lipogram_length_templates):
        assert table("de")["consonantal_lipogram"].endswith(FOLD)


def test_the_german_prisoners_template_names_the_tall_umlauts() -> None:
    assert "ä, ö, ü und ß" in templates("de")["prisoners_constraint"]


def test_the_german_files_use_german_quotes_only() -> None:
    for pid, text in _all_templates("de"):
        assert '"' not in text and "”" not in text, pid
        assert text.count("„") == text.count("“"), pid


# --- wrapper text (R192) -----------------------------------------------------------------------


def _report(violations: list[Violation], score: float = 0.25) -> Report:
    return Report(procedure="lipogram", satisfied=False, score=score, violations=violations)


def test_a_german_prompt_has_the_german_floor_and_fence() -> None:
    instance = mint("lipogram", "de", 1, level="hard")
    assert instance.word_floor is not None
    prompt = render_prompt(instance)
    floor = f"Schreibe mindestens {instance.word_floor} Wörter (Ziffern zählen nicht als Wörter)."
    assert prompt.endswith(f"{FOLD}\n\n{floor}\n\n{_FENCE_INSTRUCTION['de']}")
    assert not is_feedback(prompt)


def test_german_feedback_reads_in_german() -> None:
    report = _report([Violation(rule="letter", found="e", expected="kein e", offset=3)])
    text = render_feedback(report, "de", LengthVerdict(words=75, floor=300, met=False))
    assert text == (
        "Ein Prüfprogramm hat festgestellt, dass dein Text die Vorgabe nicht erfüllt. "
        "Überarbeite ihn.\n"
        "Punktzahl: 0.062 (1 bedeutet, dass die Vorgabe erfüllt ist).\n"
        '- Regel below_word_floor, gefunden "75 Wörter", erwartet "mindestens 300 Wörter"\n'
        '- Regel letter, gefunden "e", erwartet "kein e", bei Zeichen 3 deines Textes, ab 0 '
        "gezählt\n\n" + _FENCE_INSTRUCTION["de"]
    )
    assert is_feedback(text)


def test_german_ceiling_count_and_blind_feedback_read_in_german() -> None:
    met = Report(procedure="lipogram", satisfied=True, score=1.0, violations=[])
    above = LengthVerdict(words=90, floor=75, met=False, ceiling=83)
    located = render_feedback(met, "de", above).splitlines()
    assert located[0] == "Dein Text erfüllt die Vorgabe, ist aber zu lang. Überarbeite ihn."
    assert located[2].endswith('erwartet "höchstens 83 Wörter"')
    counted = render_feedback(
        _report([Violation(rule="letter", found="", expected="")] * 2), "de", mode="count"
    )
    assert "- Regel letter: 2 Verstöße" in counted.splitlines()
    blind = render_feedback(_report([]), "de", mode="blind")
    assert blind.startswith("Ein Prüfprogramm hat festgestellt, dass dein Text die Aufgabe")
    assert is_feedback(blind)


@pytest.mark.parametrize("status", prompts.FORMAT_REPAIR_STATUSES)
def test_german_format_feedback_reads_in_german(status: Any) -> None:
    text = render_format_feedback(status, "de")
    assert text.startswith("Deine Antwort") and text.endswith(_FENCE_INSTRUCTION["de"])
    assert is_feedback(text)


def test_german_is_a_prompt_and_a_feedback_language() -> None:
    assert "de" in prompts.PROMPT_LANGS and "de" in prompts.FEEDBACK_LANGS


# --- the German snapshots (R193) ---------------------------------------------------------------

DATA = Path(__file__).parent / "data"
SNAPSHOT_SEEDS = (1, 2, 3)


def _entry(instance: Instance, witness: Callable[[Instance], str] | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "instance": json.loads(instance.model_dump_json()),
        "prompt": render_prompt(instance),
    }
    if witness is not None:
        entry["witness_sha256"] = hashlib.sha256(witness(instance).encode()).hexdigest()
    return entry


def _lipogram_snapshot() -> dict[str, Any]:
    entries = [
        _entry(lipograms.mint_lipogram(size, "de", seed))
        for size in lipograms.SIZES
        for seed in SNAPSHOT_SEEDS
    ]
    return {"text": {"inputs": _lipogram_inputs()}, "entries": entries}


def _length_snapshot() -> dict[str, Any]:
    entries = [
        _entry(lipograms.mint_length_lipogram(words, "de", seed))
        for words in lipograms.LENGTHS
        for seed in SNAPSHOT_SEEDS
    ]
    return {"text": {"inputs": _length_inputs()}, "entries": entries}


def _chronogram_snapshot() -> dict[str, Any]:
    entries = [
        _entry(chronograms.mint_chronogram(words, "de", seed), chronograms.witness)
        for words in chronograms.RUNGS
        for seed in SNAPSHOT_SEEDS
    ]
    return {"text": {"inputs": _chronogram_inputs()}, "entries": entries}


def _vigilance_snapshot() -> dict[str, Any]:
    entries = [
        _entry(vigilance.mint_vigilance(pid, "de", seed), vigilance.witness)
        for pid in vigilance.ROWS
        for seed in SNAPSHOT_SEEDS
    ]
    return {"text": {"inputs": _vigilance_inputs()}, "entries": entries}


def _prompt_snapshot() -> dict[str, Any]:
    """The constraints suite: one prompt per German pool row at easy and at hard, seed 1."""
    rows, _ = mintable_pool("de")
    entries = [
        _entry(mint(row.procedure_id, "de", 1, level=level))
        for row in rows
        for level in ("easy", "hard")
    ]
    return {"text": {"inputs": _prompt_inputs()}, "entries": entries}


#: Each German snapshot: its file, the version it is written at and its content.
SNAPSHOTS: dict[str, tuple[Path, str, Callable[[], dict[str, Any]]]] = {
    "prompt": (DATA / "prompt-snapshot.de.json", "prompt_template_version", _prompt_snapshot),
    "lipogram": (
        DATA / "lipogram-snapshot.de.json",
        "lipogram_template_version",
        _lipogram_snapshot,
    ),
    "lipogram_length": (
        DATA / "lipogram-length-snapshot.de.json",
        "lipogram_length_template_version",
        _length_snapshot,
    ),
    "chronogram": (
        DATA / "chronogram-snapshot.de.json",
        "chronogram_template_version",
        _chronogram_snapshot,
    ),
    "vigilance": (
        DATA / "vigilance-snapshot.de.json",
        "vigilance_template_version",
        _vigilance_snapshot,
    ),
}


def _snapshot_versions(name: str) -> dict[str, str]:
    _, key, _ = SNAPSHOTS[name]
    return {key: VERSIONS[name][0]["de"]}


def write_snapshots() -> None:
    """Rewrite every German snapshot at its current German version (refused for new content
    under a version its history records)."""
    for name, (path, _, content) in SNAPSHOTS.items():
        versioned_snapshot.write(path, _snapshot_versions(name), content())


@pytest.mark.parametrize("name", list(SNAPSHOTS))
def test_each_german_suite_matches_its_snapshot(name: str) -> None:
    path, _, content = SNAPSHOTS[name]
    try:
        versioned_snapshot.check(path, _snapshot_versions(name), content())
    except AssertionError as error:
        raise AssertionError(
            f"{path.name}: the German draws or prompts changed: bump the German version and "
            f"append ({error})"
        ) from error


def test_each_german_snapshot_history_starts_at_version_1() -> None:
    for name, (path, key, _) in SNAPSHOTS.items():
        recorded = json.loads(path.read_text(encoding="utf-8"))
        assert next(iter(recorded["history"])) == f"{key}=1", name
