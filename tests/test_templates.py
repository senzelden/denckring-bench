"""The bench's prompt templates: the renderer's rules and the guards that keep each template
honest about its checker (spec D6).

The templates were copied from denckring's audited hints; the guards that protected them there
(upstream `tests/test_prompt_hints.py`) now run here, against the bench's text and the
installed checkers. They assert rules, not wording, so a template rewritten for a good reason
stays green as long as it still obeys them.
"""

import re
from types import SimpleNamespace
from typing import Any

import pytest
from denckring import (
    InvalidParams,
    Lang,
    UnknownProcedure,
    all_procedures,
    check,
    describe,
    golden_cases,
)
from pydantic import BaseModel

from denckring_bench import templates as templates_module
from denckring_bench.chronograms import PROCEDURE_ID as CHRONOGRAM_ROW
from denckring_bench.chronograms import RUNGS as CHRONOGRAM_RUNGS
from denckring_bench.chronograms import mint_chronogram
from denckring_bench.lipograms import LENGTHS, mint_length_lipogram, mint_lipogram
from denckring_bench.lipograms import PROCEDURE_ID as LIPOGRAM_ROW
from denckring_bench.lipograms import SIZES as LIPOGRAM_SIZES
from denckring_bench.mint import from_fixture, mint, mintable_pool, placeholder_schemas
from denckring_bench.positions import KINDS as POSITION_KINDS
from denckring_bench.positions import LENGTHS as POSITION_LENGTHS
from denckring_bench.positions import UNIT as POSITION_UNIT
from denckring_bench.positions import mint_positions
from denckring_bench.templates import (
    COMPOSITES,
    EXCUSING_ROLES,
    LADDER_PLACEHOLDERS,
    SUITE_PLACEHOLDERS,
    SUITES,
    TURN_PARTS,
    CompositeTemplate,
    MalformedTemplateFile,
    NoPromptTemplate,
    Omissions,
    TurnPart,
    UnsetTemplateParameter,
    chronogram_templates,
    lipogram_length_templates,
    lipogram_templates,
    omissions,
    parse_omissions,
    parse_templates,
    parse_turn_templates,
    placeholders,
    positions_templates,
    render_hint,
    role_excused,
    show,
    suite_placeholders,
    template,
    templates,
    transform_templates,
    turn_templates,
    unexplained,
)
from denckring_bench.turns import mint_control, mint_conversation, turn_instance

PROCEDURES = all_procedures()
TEMPLATES = dict(templates("en"))
IDS = sorted(TEMPLATES)


def _langs_of(prefix: str) -> list[Lang]:
    """Every language with a packaged `<prefix>.<lang>.toml` (spec D18: the guards run over every
    language a file of that kind is packaged in)."""
    names = [f.name for f in templates_module.data_dir().iterdir()]
    langs: list[Lang] = [
        name.removeprefix(f"{prefix}.").removesuffix(".toml")  # type: ignore[misc]
        for name in sorted(names)
        if name.startswith(f"{prefix}.") and name.endswith(".toml")
    ]
    return langs


def _template_langs() -> list[Lang]:
    return _langs_of("prompts")


TEMPLATED = [(pid, lang) for lang in _template_langs() for pid in sorted(templates(lang))]
TEMPLATED_IDS = [f"{pid}:{lang}" for pid, lang in TEMPLATED]


def _properties(pid: str) -> dict[str, Any]:
    properties: dict[str, Any] = PROCEDURES[pid].params_schema().get("properties", {})
    return properties


# --- the renderer ---------------------------------------------------------------------------


def test_there_are_english_templates() -> None:
    assert TEMPLATES


def test_a_minted_parameter_reaches_the_prompt() -> None:
    assert '"q"' in render_hint("lipogram", "en", {"forbidden": "q"})
    assert '"q"' not in render_hint("lipogram", "en", {})


def test_parameters_are_validated_as_check_validates_them() -> None:
    with pytest.raises(InvalidParams):
        render_hint("lipogram", "en", {"forbidden": "qq"})
    with pytest.raises(InvalidParams):
        check("lipogram", "text", lang="en", forbidden="qq")
    with pytest.raises(InvalidParams):
        render_hint("lipogram", "en", {"forbiden": "q"})


def test_a_value_the_validator_normalises_is_rendered_normalised() -> None:
    assert '"a"' in render_hint("abecedarian", "en", {"start": "A"})


def test_a_list_renders_as_its_items_joined_by_comma_and_space() -> None:
    assert show([5, 7, 5]) == "5, 7, 5"
    assert show(("a", "b")) == "a, b"
    assert show("abc") == "abc", "a string is a sequence too, and is kept whole"
    pid, param = next(
        (pid, name)
        for pid in IDS
        if pid not in COMPOSITES
        for name in placeholders(TEMPLATES[pid])
        if _properties(pid).get(name, {}).get("type") == "array"
    )
    values = [5, 7, 5] if _properties(pid)[param]["items"].get("type") == "integer" else ["x", "y"]
    assert show(values) in render_hint(pid, "en", {param: values})


def test_a_placeholder_left_unset_is_refused_by_name() -> None:
    pid = next(
        pid
        for pid in IDS
        if pid not in COMPOSITES
        and not PROCEDURES[pid].params_schema().get("required")
        and any(
            PROCEDURES[pid].params_model().model_fields[name].get_default() is None
            and not PROCEDURES[pid].params_model().model_fields[name].is_required()
            for name in placeholders(TEMPLATES[pid])
        )
    )
    with pytest.raises(UnsetTemplateParameter) as raised:
        render_hint(pid, "en", {})
    assert raised.value.param in placeholders(TEMPLATES[pid])


def test_a_row_without_a_template_in_the_language_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No fallback to another language, and no fallback to upstream's catalogue."""
    with pytest.raises(NoPromptTemplate):
        render_hint("lipogram", "fr", {})
    assert template("lipogram", "fr") is None
    without = {pid: text for pid, text in TEMPLATES.items() if pid != "lipogram"}
    monkeypatch.setattr(templates_module, "templates", lambda lang: without)
    with pytest.raises(NoPromptTemplate):
        render_hint("lipogram", "en", {})


def test_a_composite_row_is_refused_and_never_in_the_pool() -> None:
    """Ruling R19's composite rendering is not carried over: no composite is in the pool."""
    rows, _ = mintable_pool("en")
    assert not COMPOSITES & {r.procedure_id for r in rows}
    for pid in COMPOSITES:
        with pytest.raises(CompositeTemplate):
            render_hint(pid, "en", {})


def test_an_unknown_procedure_raises_what_check_raises() -> None:
    with pytest.raises(UnknownProcedure):
        check("no_such_row", "text", lang="en")
    with pytest.raises(UnknownProcedure):
        render_hint("no_such_row", "en", {})


@pytest.mark.parametrize(
    "text",
    [
        "[en]\nlipogram = 3\n",
        '[en]\nlipogram = ""\n',
        '[en.lipogram]\nx = "y"\n',
        '[de]\nlipogram = "Write."\n',
        '[en]\nlipogram = "Write."\n[de]\nlipogram = "Schreib."\n',
    ],
)
def test_a_malformed_template_file_is_refused_on_load(text: str) -> None:
    with pytest.raises(MalformedTemplateFile):
        parse_templates(text, "en", "prompts.en.toml")


def test_a_well_formed_template_file_loads() -> None:
    assert parse_templates('[en]\nlipogram = "Write."\n', "en", "f") == {"lipogram": "Write."}


@pytest.mark.parametrize(
    "text",
    [
        "[house]\nsource = 1\n",
        '[rows.lipogram]\nforbidden = ""\n',
        'rows = "x"\n',
        '[other]\nx = "y"\n',
    ],
)
def test_a_malformed_omissions_file_is_refused_on_load(text: str) -> None:
    with pytest.raises(MalformedTemplateFile):
        parse_omissions(text, "prompt_omissions.toml")


def test_an_empty_template_counts_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(templates_module, "templates", lambda lang: {"lipogram": ""})
    assert template("lipogram", "en") is None


# --- guards ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("pid", "lang"), TEMPLATED, ids=TEMPLATED_IDS)
def test_every_template_belongs_to_a_registered_row(pid: str, lang: Lang) -> None:
    assert pid in PROCEDURES, f"{pid}:{lang}: a template for no installed row"


@pytest.mark.parametrize(("pid", "lang"), TEMPLATED, ids=TEMPLATED_IDS)
def test_every_placeholder_names_a_parameter_of_its_row(pid: str, lang: Lang) -> None:
    """A placeholder naming no parameter can never be filled."""
    named = placeholders(templates(lang)[pid])
    unknown = sorted(set(named) - set(_properties(pid)))
    assert not unknown, f"{pid}:{lang}: placeholders {unknown} name no parameter"


def test_every_packaged_template_file_is_checked() -> None:
    assert {"en", "de"} <= set(_template_langs())
    assert len(TEMPLATED) == sum(len(templates(lang)) for lang in _template_langs())
    for prefix in ("lipograms", "lipograms-length", "chronograms"):
        assert {"en", "de"} <= set(_langs_of(prefix)), prefix


def test_a_length_ladder_file_is_no_size_ladder_file() -> None:
    """`lipograms-length.<lang>.toml` starts with "lipograms" but is not a `lipograms.` file."""
    assert len(_langs_of("lipograms")) == len(set(_langs_of("lipograms")))
    assert all("length" not in lang for lang in _langs_of("lipograms"))


@pytest.mark.parametrize(("pid", "lang"), TEMPLATED, ids=TEMPLATED_IDS)
def test_every_parameter_is_stated_or_listed_as_omitted(pid: str, lang: Lang) -> None:
    """The prompt states what the checker judges: a parameter the template leaves at its
    default is a deliberate omission with a reason, never an accident. A new checker
    parameter, or a placeholder dropped from a template, fails here until it is stated or
    listed in `data/prompt_omissions.toml`."""
    missing = unexplained(pid, templates(lang)[pid], omissions().rows)
    assert not missing, f"{pid}:{lang}: {missing} neither stated nor listed as omitted"


def test_every_row_omission_is_a_real_parameter_left_unstated() -> None:
    listed = omissions()
    for pid, params in listed.rows.items():
        assert pid in PROCEDURES, f"omissions for {pid}, which is no installed row"
        texts = [templates(lang)[pid] for lang in _template_langs() if pid in templates(lang)]
        assert texts, f"omissions for {pid}, which has no template"
        for name in params:
            assert name in _properties(pid), f"{pid}.{name} is not a parameter"
            assert not any(name in placeholders(text) for text in texts), (
                f"{pid}.{name} is stated by a template, so it is not omitted"
            )


def test_every_house_omission_is_a_parameter_of_some_templated_row() -> None:
    listed = omissions()
    assert listed.house
    for name in listed.house:
        assert any(name in _properties(pid) for pid, _ in TEMPLATED), name


# --- omissions a published role already excuses ----------------------------------------------


def test_only_a_reading_policy_or_an_apply_only_parameter_is_excused_by_its_role() -> None:
    """Ruling R143. A policy never changes the task; every other role keeps a reason, because
    its default may be the strict state the template must state."""
    assert {"policy", "apply_only"} == EXCUSING_ROLES
    assert {"fold_diacritics"} <= role_excused("tautogram")  # policy
    assert "unknown_rhyme" in role_excused("rhyme_scheme")  # policy
    assert "allow_identical" not in role_excused("rhyme_scheme")  # leniency, strict at False
    assert "min_letters" not in role_excused("eodermdrome")  # switch, on at 2
    assert "perfect" not in role_excused("pangram")  # switch, off
    assert "max_distance" not in role_excused("paronomasia")  # tolerance
    assert "max_words" not in role_excused("proteus_verse")  # budget
    assert "forbidden" not in role_excused("lipogram")  # task
    assert "initial" not in role_excused("tautogram")  # inferred
    assert not {"dictionary", "source"} & role_excused("n_plus_7")  # material


def test_the_omission_guard_names_a_strict_default_no_entry_explains() -> None:
    """Red-proof: with no `[rows.rhyme_scheme]` entry, the leniency whose default refuses a word
    rhyming with itself is named, while its reading policy stays excused by role."""
    text = templates("en")["rhyme_scheme"]
    assert unexplained("rhyme_scheme", text, {}) == ["allow_identical"]
    assert "allow_identical" in omissions().rows["rhyme_scheme"]


def _redundant(listed: Omissions) -> list[str]:
    """Listed omissions a published role already excuses wherever they apply: a `[house]` name
    for every templated row that has it, a per-template entry for its row."""
    found = [
        f"house.{name}"
        for name in listed.house
        if all(name in role_excused(pid) for pid, _ in TEMPLATED if name in _properties(pid))
    ]
    tables = {
        "rows": listed.rows,
        "transforms": listed.transforms,
        "lipograms": listed.lipograms,
        "chronogram": listed.chronogram,
        "positions": listed.positions,
    }
    for key, table in tables.items():
        for pid, params in table.items():
            found += [f"{key}.{pid}.{name}" for name in params if name in role_excused(pid)]
    return sorted(found)


def test_no_omission_is_listed_that_a_published_role_already_excuses() -> None:
    """The file holds only what no role states: an entry a role excuses is a second, private
    reason that can drift from the published one."""
    assert not _redundant(omissions())


def test_the_redundancy_guard_names_an_entry_a_role_excuses() -> None:
    """Red-proof: a reading policy listed again is named, house-wide or per row; a leniency, a
    switch and material, which no role excuses, are not."""
    text = (
        '[house]\nfold_diacritics = "why"\nsource = "why"\n'
        '[rows.sonnet]\nfeminine_ending = "why"\nunknown_rhyme = "why"\n'
        '[chronogram.chronogram]\nmin_letters = "why"\n'
        '[rows.n_plus_7]\ndictionary = "why"\n'
    )
    assert _redundant(parse_omissions(text, "f")) == [
        "house.fold_diacritics",
        "rows.sonnet.unknown_rhyme",
    ]


#: How the eodermdrome template states its checker's default `min_letters` (ruling R144): the
#: default is on, at 2, so the template states it in prose and lists it as an omission.
EODERMDROME_FLOOR = ("of at least two letters", 2)


def test_the_eodermdrome_template_states_the_letter_floor_the_checker_holds() -> None:
    phrase, letters = EODERMDROME_FLOOR
    assert phrase in TEMPLATES["eodermdrome"]
    assert _properties("eodermdrome")["min_letters"]["default"] == letters
    assert "min_letters" in omissions().rows["eodermdrome"]
    short = check("eodermdrome", "a" * (letters - 1), lang="en")
    assert "too_short" in {v.rule for v in short.violations}
    assert check("eodermdrome", "a" * letters, lang="en").satisfied


#: What every template of a row carrying `allow_identity` says, the switch being off (its
#: default since denckring 0.4.0, and a house omission whose reason is this sentence): the
#: checker's `unchanged` rule. English only: no row that refuses a copy is in another language's
#: files (spec D18 has no German transform and no German identity row), so the sentence and the
#: copies the checker refuses are English facts; a test below holds that no other language has
#: such a template, and would need this sentence's translation first.
COPY_RULE = (
    "Do not hand back the source itself: a text whose letters are exactly the source's, all of "
    "them and no others, in the source's order, fails as a copy however it is spaced, "
    "punctuated or capitalised, unless no other answer exists."
)

#: The rows that refuse a copy of their source.
IDENTITY_ROWS = sorted(pid for pid in PROCEDURES if "allow_identity" in _properties(pid))

#: A source for a row no English golden case gives one.
FALLBACK_SOURCES = {"buchstabwechsel": "Albert Einstein"}


def _copy_rule_missing(texts: dict[str, str]) -> list[str]:
    return sorted(
        pid for pid, text in texts.items() if "allow_identity" in _properties(pid)
        if COPY_RULE not in text
    )  # fmt: skip


def _unguarded(texts: dict[str, str]) -> list[str]:
    """The rows refusing a copy that have no template in `texts`, so no guard reads their copy
    rule."""
    return [pid for pid in IDENTITY_ROWS if pid not in texts]


def test_the_copy_rule_guard_names_a_row_with_no_template() -> None:
    """Red-proof: a row refusing a copy that the English templates dropped is named."""
    texts = {pid: text for pid, text in TEMPLATES.items() if pid != "anagram"}
    assert _unguarded(texts) == ["anagram"]


def _suite_template_families(lang: Lang) -> list[dict[str, str]]:
    """Each suite's templates by row, a turn's parts joined, so the copy guard reads every kind
    of template the house reason speaks of."""
    return [
        dict(lipogram_templates(lang)),
        dict(lipogram_length_templates(lang)),
        dict(chronogram_templates(lang)),
        dict(positions_templates(lang)),
        {pid: "\n".join(parts.values()) for pid, parts in turn_templates(lang).items()},
    ]


def test_the_copy_guard_reads_a_suite_template_of_a_row_that_refuses_a_copy() -> None:
    """Red-proof: a suite template of a row with `allow_identity` and no copy sentence is named."""
    pid = IDENTITY_ROWS[0]
    assert _copy_rule_missing({pid: "a suite template"}) == [pid]
    assert _copy_rule_missing({pid: COPY_RULE}) == []
    assert all(_suite_template_families("en"))


def test_every_template_of_a_row_that_refuses_a_copy_says_so() -> None:
    """`allow_identity` is a leniency whose default, off, is the strict state, so no role
    excuses it (ruling R143): it is a house omission because that state is stated in prose,
    and every template of such a row, in the constraints, transform and every suite's files,
    carries `COPY_RULE`."""
    assert IDENTITY_ROWS and not _unguarded(dict(TEMPLATES))
    for lang in _template_langs():
        assert not _copy_rule_missing(dict(templates(lang))), lang
        assert not _copy_rule_missing(dict(transform_templates(lang))), lang
        for family in _suite_template_families(lang):
            assert not _copy_rule_missing(family), (lang, sorted(family))
    assert "allow_identity" in omissions().house
    assert not any("allow_identity" in role_excused(pid) for pid in IDENTITY_ROWS)


def test_no_other_language_has_a_template_of_a_row_that_refuses_a_copy() -> None:
    """`COPY_RULE` is English; the guard above would name a German identity row as missing it,
    and this names it first, as needing the sentence in its own language."""
    for lang in _template_langs():
        if lang == "en":
            continue
        tables = [templates(lang), transform_templates(lang), *_suite_template_families(lang)]
        held = sorted({pid for table in tables for pid in table if pid in IDENTITY_ROWS})
        assert not held, f"{lang}: {held} need the copy rule in {lang}"


def test_the_copy_rule_guard_names_a_template_that_drops_it() -> None:
    """Red-proof: a template of a row that refuses a copy fails without the sentence."""
    texts = {"anagram": "Rearrange the letters.", "lipogram": "Avoid {forbidden}."}
    assert _copy_rule_missing(texts) == ["anagram"]


def _copy(source: str) -> str:
    """`source` respaced, repunctuated and capitalised: still a copy, as `COPY_RULE` says."""
    return "  " + ", ".join(source.upper().split()) + " !"


@pytest.mark.parametrize("pid", IDENTITY_ROWS)
def test_the_copy_the_templates_name_is_the_one_the_checker_refuses(pid: str) -> None:
    cases = [
        c.params for c in golden_cases() if c.procedure == pid and c.lang == "en"
        if "source" in c.params
    ] or [{"source": FALLBACK_SOURCES[pid]}]  # fmt: skip
    for params in cases:
        copy = _copy(params["source"])
        rules = {v.rule for v in check(pid, copy, lang="en", **params).violations}
        assert "unchanged" in rules, (pid, params["source"])
        lenient = check(pid, copy, lang="en", **{**params, "allow_identity": True})
        assert "unchanged" not in {v.rule for v in lenient.violations}
        # "exactly ... and no others": the source's letters in order plus more are no copy.
        superset = f"{copy} zebra"
        more = {v.rule for v in check(pid, superset, lang="en", **params).violations}
        assert "unchanged" not in more, (pid, params["source"])


#: How an English template names each mark `clause_spans` splits on; it also cuts at every
#: line break. English only: the clause-unit rows (anaphora, epistrophe) declare no German, so
#: no German template names a clause mark (a test below holds it).
CLAUSE_MARK_NAMES: dict[str, str] = {
    ",": "comma",
    ";": "semicolon",
    ":": "colon",
    "\n": "line break",
}


def _clause_unit_rows() -> list[str]:
    return [pid for pid in IDS if "clause" in _properties(pid).get("unit", {}).get("enum", [])]


def test_there_is_a_clause_unit_row_to_guard() -> None:
    assert _clause_unit_rows(), "no template of a clause-unit row: is the unit schema still read?"


def test_only_english_has_a_clause_unit_template() -> None:
    """`CLAUSE_MARK_NAMES` is English; a clause-unit row in another language needs its names."""
    for lang in _template_langs():
        if lang != "en":
            assert not set(_clause_unit_rows()) & set(templates(lang)), lang


def _clause_marks(pid: str) -> str:
    """The punctuation that ends a clause: the published `reading.units` clause marks that are
    not line breaks (every line break ends a clause too; the templates name it once, as "\\n")."""
    units = describe(pid).reading.units
    marks = "".join(mark for mark in units["clause"] if mark not in units["line"])
    assert marks, f"{pid}: describe().reading.units has no clause marks beyond line breaks"
    return marks


def test_clause_marks_refuse_to_come_back_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Were `reading.units["clause"]` empty or renamed, the clause guards would pass vacuously."""
    reading = SimpleNamespace(units={"clause": "\n", "line": "\n"})
    monkeypatch.setitem(globals(), "describe", lambda pid: SimpleNamespace(reading=reading))
    with pytest.raises(AssertionError, match="no clause marks"):
        _clause_marks("anything")


@pytest.mark.parametrize("pid", _clause_unit_rows())
def test_every_clause_break_mark_has_an_english_name(pid: str) -> None:
    assert set(_clause_marks(pid)) <= set(CLAUSE_MARK_NAMES), "name the new mark for the templates"


@pytest.mark.parametrize("pid", _clause_unit_rows())
def test_a_clause_unit_template_names_every_mark_that_ends_a_clause(pid: str) -> None:
    """A clause is whatever `clause_spans` cuts at, not a grammatical clause, and the prompt
    is the only place a writer can learn where the cuts fall."""
    marks = [*_clause_marks(pid), "\n"]
    unnamed = [mark for mark in marks if CLAUSE_MARK_NAMES[mark] not in TEMPLATES[pid]]
    assert not unnamed, f"{pid}: the template never says a clause ends at {unnamed}"


#: A quoted literal: straight or curly, double or single. A straight single quote opens only
#: where no letter precedes it and closes only where none follows, so the apostrophes of
#: "don't" and "one's" are not quotes. A curly closing quote doubles as the typographic
#: apostrophe, so it closes only before a non-letter. One holding a placeholder quotes the
#: instance's value ("{forbidden}") and is skipped. German quotes open low and close high
#: („…“, spec D18), so they are tried first: their closing mark is English's opening one.
QUOTED = re.compile(
    r"„([^“]*)“"
    r"|\"([^\"]*)\""
    r"|“([^”]*)”"
    r"|(?<!\w)'([^'\s](?:[^']*\S)?)'(?!\w)"
    r"|‘(.+?)’(?!\w)"
)
#: The phrase an example marker introduces, up to the next clause punctuation; the German
#: markers (spec D18) beside the English ones, "wie etwa" before "etwa".
EXAMPLE_PHRASE = re.compile(
    r"(?:\b(?:such as|as in|e\.g\.|for example|for instance|like"
    r"|wie etwa|zum Beispiel|beispielsweise|etwa)|\bz\. B\.)"
    r",?\s+([^;:.()]+?)(?=[,;:.()]|$)",
    re.IGNORECASE,
)
#: "as stressed spells desserts": an example given as a worked transformation.
WORKED_EXAMPLE = re.compile(r"\bas (\w+) (?:spells|becomes|reads|turns into) (\w+)", re.IGNORECASE)
_QUOTE_MARKS = "\"'“‘„"
#: Where a listed example phrase splits into items, in English and German.
_ITEM_SPLIT = re.compile(r",| or | and | oder | und ")


def template_examples(text: str) -> list[str]:
    """Every example a template offers: quoted literals, listed items and worked examples."""
    found = [
        literal
        for match in QUOTED.finditer(text)
        if (literal := next((group for group in match.groups() if group), ""))
        and "{" not in literal
    ]
    for match in EXAMPLE_PHRASE.finditer(text):
        phrase = match.group(1)
        if not any(mark in phrase for mark in _QUOTE_MARKS):
            found += [item.strip() for item in _ITEM_SPLIT.split(phrase) if item.strip()]
    for match in WORKED_EXAMPLE.finditer(text):
        found += [match.group(1), match.group(2)]
    return found


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('Omit "{forbidden}" and write "abso-bloody-lutely".', ["abso-bloody-lutely"]),
        ("Write “tartar”.", ["tartar"]),
        ("Write 'tartar' twice.", ["tartar"]),
        ("Write ‘tartar’ twice.", ["tartar"]),
        ("Use doubled words, such as tartar or couscous.", ["tartar", "couscous"]),
        ("Split words, as in abso bloody lutely.", ["abso bloody lutely"]),
        ("Use doubled words, e.g. couscous.", ["couscous"]),
        ("Use doubled words, for example couscous.", ["couscous"]),
        ("Use doubled words, for instance couscous.", ["couscous"]),
        ("Use doubled words like couscous.", ["couscous"]),
        # The upstream semordnilap hint at 88d8b49: the leak the guard exists for.
        (
            "Write a list of words and nothing else, every one of them spelling a different"
            " word backwards, as stressed spells desserts.",
            ["stressed", "desserts"],
        ),
        ("Change a letter, as cat becomes cut.", ["cat", "cut"]),
        # Apostrophes inside or after a word are not quotes.
        ("Don't repeat one's words or the writers' lines.", []),
        ("Don’t repeat one’s words.", []),
        # German (spec D18): low-high quotes and the German example markers.
        ("Schreibe „Kuckuck“.", ["Kuckuck"]),
        ("Lass „{forbidden}“ aus und schreibe „Wauwau“.", ["Wauwau"]),
        ("Verdopple Wörter wie etwa Wauwau oder Bonbon.", ["Wauwau", "Bonbon"]),
        ("Verdopple Wörter, z. B. Bonbon.", ["Bonbon"]),
        ("Verdopple Wörter, zum Beispiel Wauwau und Bonbon.", ["Wauwau", "Bonbon"]),
        ("Verdopple Wörter, etwa Bonbon.", ["Bonbon"]),
        ("Verdopple Wörter, beispielsweise Bonbon.", ["Bonbon"]),
    ],
)
def test_template_examples_finds_every_kind_of_example(text: str, expected: list[str]) -> None:
    assert template_examples(text) == expected


#: Values for template slots that default to `None` ("inferred") and that no golden case of
#: the row sets, so an example can still be judged against a task.
UNFIXTURED_SLOTS: dict[str, dict[str, Any]] = {
    "ideenwuerfeln": {"headword": "Zeit"},
    "llull_figure": {"level": "absolute"},
    "renga": {"links": 3},
    "reverse_snowball": {"start": 6},
    "serial_lipogram": {"start": "a"},
    "snowball": {"start": 1},
    "snowball_sentence": {"start": 1},
}


def _default_values(model: type[BaseModel]) -> dict[str, Any]:
    return {
        name: field.get_default(call_default_factory=True)
        for name, field in model.model_fields.items()
        if not field.is_required() and field.get_default(call_default_factory=True) is not None
    }


def _judged_params(pid: str, lang: Lang = "en") -> list[dict[str, Any]]:
    """Every task the template in `lang` can state: its defaults (or, where they do not fill it,
    each of the language's golden cases' params), plus every instance the bench mints or takes
    from a fixture in that language."""
    procedure = PROCEDURES[pid]
    text = templates(lang)[pid]
    unfilled = set(placeholders(text)) - set(_default_values(procedure.params_model()))
    judged: list[dict[str, Any]]
    if not unfilled and not procedure.params_schema().get("required"):
        judged = [{}]
    else:
        cases = [case for case in golden_cases() if case.procedure == pid and case.lang == lang]
        judged = [dict(case.params) for case in cases if unfilled <= set(case.params)] or [
            {**UNFIXTURED_SLOTS.get(pid, {}), **case.params} for case in cases
        ]
    pool = {row.procedure_id for row in mintable_pool(lang)[0]}
    if pid in pool:
        judged += [mint(pid, lang, seed).params for seed in range(5)]
        judged += [instance.params for instance in from_fixture(pid, lang)]
    return judged


@pytest.mark.parametrize(("pid", "lang"), TEMPLATED, ids=TEMPLATED_IDS)
def test_no_example_in_a_template_is_itself_a_passing_answer(pid: str, lang: Lang) -> None:
    """A template states the task; it never hands over an answer.

    The prompt is the template and a wrapper, so an example that satisfies the checker on
    its own turns the row into a copying test: "such as couscous" in the tautonym hint made
    "couscous" a perfect score.
    """
    for example in template_examples(templates(lang)[pid]):
        for params in _judged_params(pid, lang):
            report = check(pid, example, lang=lang, **params)
            assert not report.satisfied, f"{pid}:{lang}: the example {example!r} passes {params}"


@pytest.mark.parametrize("lang", _template_langs())
def test_the_example_guard_judges_every_pool_row(lang: Lang) -> None:
    for row in mintable_pool(lang)[0]:
        assert _judged_params(row.procedure_id, lang), row.procedure_id


# --- the lipogram template (spec D10) -------------------------------------------------------
#
# The same guards, over `data/lipograms.<lang>.toml` and its own omissions. Its `{words}` is the
# suite's stated floor, a suite placeholder (`SUITE_PLACEHOLDERS`): the guard admits exactly
# those names beside the row's parameters, and no other suite has any.

LIPOGRAM_TEMPLATES = dict(lipogram_templates("en"))
LIPOGRAM_IDS = sorted(LIPOGRAM_TEMPLATES)
TURN_TEMPLATES = dict(turn_templates("en"))
#: Every packaged language's lipogram suite template, as (row, language).
LIPOGRAM_LANGS = _langs_of("lipograms")
LIPOGRAM_CASES = [
    (pid, lang) for lang in LIPOGRAM_LANGS for pid in sorted(lipogram_templates(lang))
]
LIPOGRAM_CASE_IDS = [f"{pid}:{lang}" for pid, lang in LIPOGRAM_CASES]


def test_only_the_lipogram_chronogram_turns_and_positions_suites_state_placeholders() -> None:
    """For the constraints and transform templates the guard is unchanged: every placeholder
    names a parameter."""
    assert set(SUITE_PLACEHOLDERS) == set(SUITES)
    stating = {suite for suite in SUITES if SUITE_PLACEHOLDERS[suite]}
    assert stating == {"lipograms", "chronogram", "turns", "positions"}


def test_a_suite_placeholder_shadows_no_parameter_of_its_suites_rows() -> None:
    """Else `{words}` could mean the checker's value or the suite's, in any language."""
    for lang in _template_langs():
        tables = {"constraints": dict(templates(lang))}
        tables["transforms"] = dict(transform_templates(lang))
        tables["lipograms"] = dict(lipogram_templates(lang))
        tables["chronogram"] = dict(chronogram_templates(lang))
        tables["vigilance"] = tables["constraints"]  # spec D11 §3, R105: the constraints file
        tables["turns"] = dict.fromkeys(turn_templates(lang), "")  # the row ids alone are read
        tables["positions"] = dict(positions_templates(lang))
        for suite, names in SUITE_PLACEHOLDERS.items():
            for pid in tables[suite]:
                assert not names & set(_properties(pid)), f"{lang}:{suite}:{pid} {names}"


@pytest.mark.parametrize("lang", LIPOGRAM_LANGS)
def test_the_lipogram_template_is_its_one_row(lang: Lang) -> None:
    assert sorted(lipogram_templates(lang)) == [LIPOGRAM_ROW]
    assert LIPOGRAM_ROW in PROCEDURES


def _unnamed_lipogram_placeholders(pid: str, text: str) -> list[str]:
    return sorted(set(placeholders(text)) - set(_properties(pid)) - SUITE_PLACEHOLDERS["lipograms"])


@pytest.mark.parametrize(("pid", "lang"), LIPOGRAM_CASES, ids=LIPOGRAM_CASE_IDS)
def test_every_lipogram_placeholder_names_a_parameter_or_the_suites_floor(
    pid: str, lang: Lang
) -> None:
    text = lipogram_templates(lang)[pid]
    assert not _unnamed_lipogram_placeholders(pid, text)
    assert SUITE_PLACEHOLDERS["lipograms"] <= set(placeholders(text)), (
        "the template states the suite's floor"
    )


def test_the_lipogram_placeholder_guard_names_an_unknown_placeholder() -> None:
    """Red-proof: a placeholder naming neither a parameter nor the suite's floor fails."""
    text = "Write {words} words without {forbidden} or {letters}."
    assert _unnamed_lipogram_placeholders(LIPOGRAM_ROW, text) == ["letters"]
    # The admission is the suite's alone: `{words}` names no parameter of the row.
    text = LIPOGRAM_TEMPLATES[LIPOGRAM_ROW]
    assert sorted(set(placeholders(text)) - set(_properties(LIPOGRAM_ROW))) == ["words"]


def _unexplained_lipogram(pid: str, text: str) -> list[str]:
    return unexplained(pid, text, omissions().lipograms)


@pytest.mark.parametrize(("pid", "lang"), LIPOGRAM_CASES, ids=LIPOGRAM_CASE_IDS)
def test_every_lipogram_parameter_is_stated_or_listed_as_omitted(pid: str, lang: Lang) -> None:
    assert not _unexplained_lipogram(pid, lipogram_templates(lang)[pid]), (pid, lang)


def test_the_lipogram_omission_guard_names_a_parameter_the_template_drops() -> None:
    """Red-proof: without `{forbidden}` the template fails, whatever `[rows.*]` lists."""
    assert _unexplained_lipogram(LIPOGRAM_ROW, "Write {words} words.") == ["forbidden"]


def test_every_lipogram_omission_is_a_parameter_its_template_leaves_unstated() -> None:
    for pid, params in omissions().lipograms.items():
        assert pid in LIPOGRAM_TEMPLATES, f"lipogram omissions for {pid}, which has no template"
        texts = [lipogram_templates(lang)[pid] for lang in LIPOGRAM_LANGS]
        for name in params:
            assert name in _properties(pid), f"{pid}.{name}"
            assert not any(name in placeholders(text) for text in texts), f"{pid}.{name} stated"


def test_the_omissions_file_reads_lipogram_tables() -> None:
    parsed = parse_omissions('[lipograms.consonantal_lipogram]\nforbidden = "why"\n', "f")
    assert parsed.lipograms == {"consonantal_lipogram": {"forbidden": "why"}}
    assert parse_omissions("", "f").lipograms == {}


@pytest.mark.parametrize("lang", LIPOGRAM_LANGS)
def test_the_lipogram_suite_mints_exactly_the_parameters_its_template_states(lang: Lang) -> None:
    names, _ = placeholder_schemas(LIPOGRAM_ROW, lang, "lipograms")
    assert names == ("forbidden",), "the suite's floor is no drawn parameter"
    assert set(mint_lipogram(1, lang, 1).params) == set(names)


@pytest.mark.parametrize(("pid", "lang"), LIPOGRAM_CASES, ids=LIPOGRAM_CASE_IDS)
def test_no_example_in_the_lipogram_template_is_a_passing_answer(pid: str, lang: Lang) -> None:
    for example in template_examples(lipogram_templates(lang)[pid]):
        for size in LIPOGRAM_SIZES:
            for seed in range(5):
                params = mint_lipogram(size, lang, seed).params
                assert not check(pid, example, lang=lang, **params).satisfied, (example, params)


# --- the length ladder's template (spec D11 §1) ---------------------------------------------
#
# The same guards over `data/lipograms-length.<lang>.toml`, the lipogram row's second template.
# Its suite placeholders are the window's two ends (`LADDER_PLACEHOLDERS`), and it shares the
# lipogram omissions: one row, one set of parameters.

LENGTH_LANGS = _langs_of("lipograms-length")
LENGTH_CASES = [
    (pid, lang) for lang in LENGTH_LANGS for pid in sorted(lipogram_length_templates(lang))
]
LENGTH_CASE_IDS = [f"{pid}:{lang}" for pid, lang in LENGTH_CASES]


@pytest.mark.parametrize("lang", LENGTH_LANGS)
def test_the_length_template_is_the_lipogram_row(lang: Lang) -> None:
    assert sorted(lipogram_length_templates(lang)) == sorted(lipogram_templates(lang))
    assert sorted(lipogram_length_templates(lang)) == LIPOGRAM_IDS


def _unnamed_length_placeholders(pid: str, text: str) -> list[str]:
    return sorted(set(placeholders(text)) - set(_properties(pid)) - LADDER_PLACEHOLDERS)


@pytest.mark.parametrize(("pid", "lang"), LENGTH_CASES, ids=LENGTH_CASE_IDS)
def test_every_length_placeholder_names_a_parameter_or_the_window(pid: str, lang: Lang) -> None:
    text = lipogram_length_templates(lang)[pid]
    assert not _unnamed_length_placeholders(pid, text)
    assert set(placeholders(text)) >= LADDER_PLACEHOLDERS, (
        "the template states the window, floor and ceiling"
    )
    assert not LADDER_PLACEHOLDERS & set(_properties(pid)), "the window shadows a parameter"


def test_the_length_placeholder_guard_names_an_unknown_placeholder() -> None:
    """Red-proof: a placeholder naming neither a parameter nor an end of the window fails."""
    text = "Write {words} to {ceiling} words without {forbidden} or {letters}."
    assert _unnamed_length_placeholders(LIPOGRAM_ROW, text) == ["letters"]


@pytest.mark.parametrize(("pid", "lang"), LENGTH_CASES, ids=LENGTH_CASE_IDS)
def test_every_length_parameter_is_stated_or_listed_as_omitted(pid: str, lang: Lang) -> None:
    assert not _unexplained_lipogram(pid, lipogram_length_templates(lang)[pid]), (pid, lang)


#: Each language's floor phrase in the size template and the window that replaces it in the
#: length template.
LENGTH_WINDOWS: dict[str, tuple[str, str]] = {
    "en": ("at least {words} words", "at least {words} and at most {ceiling} words"),
    "de": ("mindestens {words} Wörtern", "mindestens {words} und höchstens {ceiling} Wörtern"),
}


@pytest.mark.parametrize("lang", LENGTH_LANGS)
def test_the_length_template_is_the_size_ones_with_the_floor_made_a_window(lang: Lang) -> None:
    """Every rule but the length is D10's: the size template with its floor widened."""
    size = lipogram_templates(lang)[LIPOGRAM_ROW]
    length = lipogram_length_templates(lang)[LIPOGRAM_ROW]
    floor, window = LENGTH_WINDOWS[lang]
    assert size.count(floor) == 1
    assert length == size.replace(floor, window)


@pytest.mark.parametrize("lang", LENGTH_LANGS)
def test_the_length_ladder_mints_exactly_the_parameters_its_template_states(lang: Lang) -> None:
    names, _ = placeholder_schemas(LIPOGRAM_ROW, lang, "lipograms", "length")
    assert names == ("forbidden",), "the window is no drawn parameter"
    assert set(mint_length_lipogram(LENGTHS[0], lang, 1).params) == set(names)


def test_a_length_ladder_is_the_lipogram_suites_alone() -> None:
    for suite in SUITES:
        if suite != "lipograms":
            with pytest.raises(ValueError):
                suite_placeholders(suite, "length")
    assert suite_placeholders("lipograms", "size") == SUITE_PLACEHOLDERS["lipograms"]


@pytest.mark.parametrize(("pid", "lang"), LENGTH_CASES, ids=LENGTH_CASE_IDS)
def test_no_example_in_the_length_template_is_a_passing_answer(pid: str, lang: Lang) -> None:
    for example in template_examples(lipogram_length_templates(lang)[pid]):
        for seed in range(5):
            params = mint_length_lipogram(LENGTHS[0], lang, seed).params
            assert not check(pid, example, lang=lang, **params).satisfied, (example, params)


# --- the chronogram template (spec D11 §2) ---------------------------------------------------
#
# The same guards over `data/chronograms.<lang>.toml` and its own omissions. Its `{words}` is
# the rung's floor, a suite placeholder.

CHRONOGRAM_LANGS = _langs_of("chronograms")
CHRONOGRAM_CASES = [
    (pid, lang) for lang in CHRONOGRAM_LANGS for pid in sorted(chronogram_templates(lang))
]
CHRONOGRAM_CASE_IDS = [f"{pid}:{lang}" for pid, lang in CHRONOGRAM_CASES]


@pytest.mark.parametrize("lang", CHRONOGRAM_LANGS)
def test_the_chronogram_template_is_its_one_row(lang: Lang) -> None:
    assert sorted(chronogram_templates(lang)) == [CHRONOGRAM_ROW]
    assert CHRONOGRAM_ROW in PROCEDURES


def _unnamed_chronogram_placeholders(pid: str, text: str) -> list[str]:
    own = SUITE_PLACEHOLDERS["chronogram"]
    return sorted(set(placeholders(text)) - set(_properties(pid)) - own)


@pytest.mark.parametrize(("pid", "lang"), CHRONOGRAM_CASES, ids=CHRONOGRAM_CASE_IDS)
def test_every_chronogram_placeholder_names_a_parameter_or_the_rungs_floor(
    pid: str, lang: Lang
) -> None:
    text = chronogram_templates(lang)[pid]
    assert not _unnamed_chronogram_placeholders(pid, text)
    assert SUITE_PLACEHOLDERS["chronogram"] <= set(placeholders(text)), (
        "the template states the rung's floor"
    )


def test_the_chronogram_placeholder_guard_names_an_unknown_placeholder() -> None:
    """Red-proof: a placeholder naming neither a parameter nor the floor fails."""
    text = "Write {words} words totalling {year} by {date}."
    assert _unnamed_chronogram_placeholders(CHRONOGRAM_ROW, text) == ["date"]


def _unexplained_chronogram(pid: str, text: str) -> list[str]:
    return unexplained(pid, text, omissions().chronogram)


@pytest.mark.parametrize(("pid", "lang"), CHRONOGRAM_CASES, ids=CHRONOGRAM_CASE_IDS)
def test_every_chronogram_parameter_is_stated_or_listed_as_omitted(pid: str, lang: Lang) -> None:
    assert not _unexplained_chronogram(pid, chronogram_templates(lang)[pid]), (pid, lang)


def test_the_chronogram_omission_guard_names_a_parameter_the_template_drops() -> None:
    """Red-proof: without `{year}` the template fails, whatever `[rows.*]` lists."""
    assert _unexplained_chronogram(CHRONOGRAM_ROW, "Write {words} words.") == ["year"]


def test_every_chronogram_omission_is_a_parameter_its_template_leaves_unstated() -> None:
    for pid, params in omissions().chronogram.items():
        texts = [chronogram_templates(lang)[pid] for lang in CHRONOGRAM_LANGS]
        assert pid in chronogram_templates("en"), f"chronogram omissions for {pid}, no template"
        for name in params:
            assert name in _properties(pid), f"{pid}.{name}"
            assert not any(name in placeholders(text) for text in texts), f"{pid}.{name} stated"


def test_the_omissions_file_reads_chronogram_tables() -> None:
    parsed = parse_omissions('[chronogram.chronogram]\nyear = "why"\n', "f")
    assert parsed.chronogram == {"chronogram": {"year": "why"}}
    assert parse_omissions("", "f").chronogram == {}


@pytest.mark.parametrize("lang", CHRONOGRAM_LANGS)
def test_the_chronogram_suite_mints_exactly_the_parameters_its_template_states(lang: Lang) -> None:
    names, _ = placeholder_schemas(CHRONOGRAM_ROW, lang, "chronogram")
    assert names == ("year",), "the rung's floor is no drawn parameter"
    assert set(mint_chronogram(CHRONOGRAM_RUNGS[0], lang, 1).params) == set(names)


@pytest.mark.parametrize(("pid", "lang"), CHRONOGRAM_CASES, ids=CHRONOGRAM_CASE_IDS)
def test_no_example_in_the_chronogram_template_is_a_passing_answer(pid: str, lang: Lang) -> None:
    examples = template_examples(chronogram_templates(lang)[pid])
    assert examples, "the additive example is found"
    for example in examples:
        for words in CHRONOGRAM_RUNGS:
            for seed in range(5):
                params = mint_chronogram(words, lang, seed).params
                assert not check(pid, example, lang=lang, **params).satisfied, (example, params)


# --- the turns templates (spec D11 §5) ------------------------------------------------------
#
# The same guards over `data/turns.<lang>.toml`: one row, three parts. Each part's suite
# placeholders are the window (`{words}`, `{ceiling}`); its omissions are the lipogram suite's.

TURN_CASES: list[tuple[str, TurnPart]] = [
    (pid, part) for pid in sorted(TURN_TEMPLATES) for part in TURN_PARTS
]


def test_the_turns_templates_are_the_lipogram_row_in_every_part() -> None:
    assert sorted(TURN_TEMPLATES) == LIPOGRAM_IDS
    assert all(sorted(parts) == sorted(TURN_PARTS) for parts in TURN_TEMPLATES.values())


def _unnamed_turn_placeholders(pid: str, text: str) -> list[str]:
    return sorted(set(placeholders(text)) - set(_properties(pid)) - SUITE_PLACEHOLDERS["turns"])


@pytest.mark.parametrize(("pid", "part"), TURN_CASES)
def test_every_turns_placeholder_names_a_parameter_or_the_window(pid: str, part: TurnPart) -> None:
    text = TURN_TEMPLATES[pid][part]
    assert not _unnamed_turn_placeholders(pid, text)
    assert SUITE_PLACEHOLDERS["turns"] <= set(placeholders(text)), "each part states its window"


def test_the_turns_placeholder_guard_names_an_unknown_placeholder() -> None:
    """Red-proof: a placeholder naming neither a parameter nor an end of the window fails."""
    text = "Continue with {words} to {ceiling} words, never {forbidden} nor {earlier}."
    assert _unnamed_turn_placeholders(LIPOGRAM_ROW, text) == ["earlier"]


@pytest.mark.parametrize(("pid", "part"), TURN_CASES)
def test_every_turns_parameter_is_stated_or_listed_as_omitted(pid: str, part: TurnPart) -> None:
    assert not _unexplained_lipogram(pid, TURN_TEMPLATES[pid][part]), (pid, part)


def test_the_turns_suite_mints_exactly_the_parameters_its_templates_state() -> None:
    for part in TURN_PARTS:
        names, _ = placeholder_schemas(LIPOGRAM_ROW, "en", "turns", part=part)
        assert names == ("forbidden",), "the window is no drawn parameter"
    assert (
        set(mint_conversation("en", 1).params) == set(mint_control("en", 1).params) == {"forbidden"}
    )


def test_a_template_part_is_the_turns_suites_alone() -> None:
    for suite in SUITES:
        if suite != "turns":
            with pytest.raises(ValueError, match="part"):
                template(LIPOGRAM_ROW, "en", suite, part="opening")
    with pytest.raises(ValueError, match="part"):
        template(LIPOGRAM_ROW, "en", "turns")


@pytest.mark.parametrize(
    "text",
    [
        '[en]\nconsonantal_lipogram = "Write."\n',
        '[en.consonantal_lipogram]\nopening = "a"\ncontinuation = "b"\n',
        '[en.consonantal_lipogram]\nopening = "a"\ncontinuation = "b"\ncontrol = "c"\nx = "d"\n',
        '[en.consonantal_lipogram]\nopening = "a"\ncontinuation = ""\ncontrol = "c"\n',
        '[de.consonantal_lipogram]\nopening = "a"\ncontinuation = "b"\ncontrol = "c"\n',
    ],
)
def test_a_malformed_turns_template_file_is_refused_on_load(text: str) -> None:
    with pytest.raises(MalformedTemplateFile):
        parse_turn_templates(text, "en", "turns.en.toml")


@pytest.mark.parametrize(("pid", "part"), TURN_CASES)
def test_no_example_in_a_turns_template_is_a_passing_answer(pid: str, part: TurnPart) -> None:
    for example in template_examples(TURN_TEMPLATES[pid][part]):
        for seed in range(5):
            conversation = mint_conversation("en", seed)
            tasks = [turn_instance(conversation, t) for t in range(1, 5)]
            for task in [*tasks, mint_control("en", seed)]:
                assert not check(pid, example, lang="en", **task.params).satisfied, example


# --- the positions templates (spec D11 §6) ---------------------------------------------------
#
# The same guards over `data/positions.<lang>.toml` and its own omissions: one template per
# kind. Its `{words}` is the target's length, a suite placeholder.

POSITION_TEMPLATES = dict(positions_templates("en"))
POSITION_IDS = sorted(POSITION_TEMPLATES)


def test_the_positions_templates_are_its_kinds() -> None:
    assert sorted(POSITION_KINDS) == POSITION_IDS
    assert all(pid in PROCEDURES for pid in POSITION_IDS)


def _unnamed_positions_placeholders(pid: str, text: str) -> list[str]:
    own = SUITE_PLACEHOLDERS["positions"]
    return sorted(set(placeholders(text)) - set(_properties(pid)) - own)


@pytest.mark.parametrize("pid", POSITION_IDS)
def test_every_positions_placeholder_names_a_parameter_or_the_targets_length(pid: str) -> None:
    assert not _unnamed_positions_placeholders(pid, POSITION_TEMPLATES[pid])
    assert SUITE_PLACEHOLDERS["positions"] <= set(placeholders(POSITION_TEMPLATES[pid])), (
        "the template states how many words"
    )


def test_the_positions_placeholder_guard_names_an_unknown_placeholder() -> None:
    """Red-proof: a placeholder naming neither a parameter nor the length fails."""
    text = "Write {words} {unit}s spelling {target} by {date}."
    assert _unnamed_positions_placeholders("acrostic", text) == ["date"]


def _unexplained_positions(pid: str, text: str) -> list[str]:
    return unexplained(pid, text, omissions().positions)


@pytest.mark.parametrize("pid", POSITION_IDS)
def test_every_positions_parameter_is_stated_or_listed_as_omitted(pid: str) -> None:
    assert not _unexplained_positions(pid, POSITION_TEMPLATES[pid]), pid


def test_the_positions_omission_guard_names_a_parameter_the_template_drops() -> None:
    """Red-proof: without `{unit}` the template fails, whatever `[rows.*]` lists."""
    assert _unexplained_positions("telestich", "Write {words} words: {target}.") == ["unit"]


def test_every_positions_omission_is_a_parameter_its_template_leaves_unstated() -> None:
    for pid, params in omissions().positions.items():
        assert pid in POSITION_TEMPLATES, f"positions omissions for {pid}, no template"
        for name in params:
            assert name in _properties(pid), f"{pid}.{name}"
            assert name not in placeholders(POSITION_TEMPLATES[pid]), f"{pid}.{name} is stated"


def test_the_omissions_file_reads_positions_tables() -> None:
    parsed = parse_omissions('[positions.acrostic]\nunit = "why"\n', "f")
    assert parsed.positions == {"acrostic": {"unit": "why"}}
    assert parse_omissions("", "f").positions == {}


def test_the_positions_suite_mints_exactly_the_parameters_its_templates_state() -> None:
    for pid in POSITION_KINDS:
        names, _ = placeholder_schemas(pid, "en", "positions")
        assert names == ("target", "unit"), "the target's length is no drawn parameter"
        instance = mint_positions(pid, POSITION_LENGTHS[0], "en", 1)
        assert set(instance.params) == set(names)
        assert instance.params["unit"] == POSITION_UNIT


@pytest.mark.parametrize("pid", POSITION_IDS)
def test_no_example_in_a_positions_template_is_a_passing_answer(pid: str) -> None:
    examples = template_examples(POSITION_TEMPLATES[pid])
    assert examples, "the word examples are found"
    for example in examples:
        for length in POSITION_LENGTHS:
            for seed in range(5):
                params = mint_positions(pid, length, "en", seed).params
                assert not check(pid, example, lang="en", **params).satisfied, (example, params)
