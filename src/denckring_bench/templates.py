"""The benchmark's own prompt templates, and the one rule that renders them (spec D6).

The templates live in `data/prompts.<lang>.toml`, copied from denckring's audited catalogue
hints and owned here since (see that file's header). A template states the task in
`str.format` placeholders naming the row's parameters, so a minted `forbidden="q"` reaches the
prompt as `q`. Rendering follows the rule denckring's `prompt_hint` used when the text was
copied, so the prompts of runs made before the move reproduce exactly:

- values are validated as `check` validates them (the row's params model), so defaults fill
  in and a bad value raises `InvalidParams` as it would there;
- a list or tuple renders as its items joined by ", ", anything else as `str()`;
- a placeholder whose value is `None` ("inferred" to a checker, nothing to a sentence) is
  refused, as is a row with no template in the language.

Composite rows are refused too: their prompt would have to state each sub-constraint with its
own parameters, and no composite is in the pool (ruling R19 is not carried over). An unknown
procedure id raises denckring's `UnknownProcedure`, as `check` would, before any template is
looked up.

A parameter a template deliberately leaves unstated is excused by the role denckring publishes
for it (`role_excused`: a reading policy or an apply-only parameter), or else listed with its
reason in `data/prompt_omissions.toml` (`omissions()`); a test holds every row's parameters to
"stated, excused or listed" (`unexplained`), and the file to listing nothing a role excuses.

The transform suite (spec D9) has its own templates, `data/transforms.<lang>.toml`, one per
transform row, rendered by the same rule (`render_hint(..., suite="transforms")`). They live
apart so the constraints templates, and the version pinned to their hash, never move with them.

The lipogram suite (spec D10) has one template, `data/lipograms.<lang>.toml`, for its one row,
`consonantal_lipogram`. It differs from the rule above in two ways, both the suite's own: it
names each forbidden letter quoted and comma-separated (`show_letters`, `SUITE_SHOW`), never as
the raw string, and its `{words}` is a suite placeholder (`SUITE_PLACEHOLDERS`), the floor the
suite states itself, given to `render_hint` as `stated` rather than as a checker parameter.

Its length ladder (spec D11 §1, `--ladder length`) has a template of its own,
`data/lipograms-length.<lang>.toml`, kept apart so the size ladder's file, and the version and
snapshot pinned to it, never move with it (ruling R93). It states the window: `{words}`, the
rung's floor, and `{ceiling}`, its ceiling (`LADDER_PLACEHOLDERS`); every other rule is the
lipogram template's.

The chronogram suite (spec D11 §2) has one template, `data/chronograms.<lang>.toml`, for its one
row, `chronogram`. Its `{words}` is a suite placeholder, the rung's floor; `{year}` is the
checker's parameter, rendered as the constraints rule renders it.

The vigilance suite (spec D11 §3, ruling R105) has no template file: its rows read the
constraints templates, and their omissions the constraints rows' (`[rows.<procedure_id>]`); its
floor is the levels' wrapper line, not a placeholder.

The turns suite (spec D11 §5) has three templates for its one row, `consonantal_lipogram`, in
`data/turns.<lang>.toml` under `[<lang>.<procedure_id>]`, one per `TurnPart`: a conversation's
`opening` (turn 1), its `continuation` (every later turn, naming only the letter that turn adds)
and the single-turn `control`. Each states its window as `{words}` and `{ceiling}`
(`SUITE_PLACEHOLDERS`) and names its letters as the lipogram suite does (`SUITE_SHOW`); its
omissions are the lipogram suite's (`[lipograms.<procedure_id>]`: one row, one set of
parameters).

The positions suite (spec D11 §6) has one template per kind, `data/positions.<lang>.toml`, for
its rows `telestich` and `acrostic` (unit `word`). Its `{words}` is a suite placeholder, the
target's length, and so is `{target_words}`, the real words the target spells; its target is
shown letter by letter, space-separated (`show_spelled`, `SUITE_SHOW`), so reading the
target off a run of letters is no part of the task; its
omissions are `[positions.<procedure_id>]` (none needed).

A German template (spec D18, R192) may name a value in a grammatical form, by a `str.format`
spec on its placeholder: `{unit}` is the singular noun, `{unit:pl}` the plural and `{unit:ein}`
the accusative with the indefinite article (`VALUE_FORMS`). A language or parameter with no
forms renders as above, so English bytes never move with them. The lipogram suites name their
letters in the language's words (`show_letters(value, lang)`).
"""

import tomllib
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from importlib.resources import files
from importlib.resources.abc import Traversable
from string import Formatter
from typing import Any, Literal, NamedTuple, get_args

from denckring import Lang, describe, get

#: The benchmark's suites (spec D9, D10, D11 §2, §3, §5): constrained writing, rewriting a given
#: source text, lipograms over a drawn set of letters, chronograms at length, the pool's letter
#: rows at length, lipograms accumulating over the turns of one conversation, and word positions
#: (telestich against acrostic, by word).
Suite = Literal[
    "constraints", "transforms", "lipograms", "chronogram", "vigilance", "turns", "positions"
]
SUITES: tuple[Suite, ...] = get_args(Suite)

#: Placeholders a suite's templates may use that name no checker parameter: values the suite
#: states itself, passed to `render_hint` as `stated` (spec D10: the lipogram floor). The D6 guard
#: "every placeholder names a parameter" admits these names and no others.
SUITE_PLACEHOLDERS: dict[Suite, frozenset[str]] = {
    "constraints": frozenset(),
    "transforms": frozenset(),
    "lipograms": frozenset({"words"}),
    "chronogram": frozenset({"words"}),
    "vigilance": frozenset(),
    "turns": frozenset({"words", "ceiling"}),
    "positions": frozenset({"words", "target_words"}),
}

#: The turns suite's templates (spec D11 §5): a conversation's first turn, each later turn, and
#: the single-turn control.
TurnPart = Literal["opening", "continuation", "control"]
TURN_PARTS: tuple[TurnPart, ...] = get_args(TurnPart)

#: The lipogram suite's ladders (spec D11 §1): `size` (D10's rungs, 1 to 4 letters at one floor)
#: or `length` (two letters at four lengths, each in a window).
Ladder = Literal["size", "length"]
LADDERS: tuple[Ladder, ...] = get_args(Ladder)

#: The suite placeholders of the length ladder's template: the window's floor and ceiling.
LADDER_PLACEHOLDERS: frozenset[str] = frozenset({"words", "ceiling"})


def suite_placeholders(suite: Suite, ladder: Ladder = "size") -> frozenset[str]:
    """The placeholders `suite`'s templates may state themselves (`SUITE_PLACEHOLDERS`), or
    with the lipogram suite's `length` ladder its window's (`LADDER_PLACEHOLDERS`)."""
    if ladder == "size":
        return SUITE_PLACEHOLDERS[suite]
    if suite != "lipograms":
        raise ValueError(f"only the lipogram suite has a {ladder} ladder, not {suite}")
    return LADDER_PLACEHOLDERS


#: Rows whose prompt cannot be one template: `multiple_constraint` would need each named
#: constraint's own hint rendered from its `constraints` entries.
COMPOSITES: frozenset[str] = frozenset({"multiple_constraint"})


class NoPromptTemplate(LookupError):
    """The row has no template in the language."""

    def __init__(self, procedure_id: str, lang: str) -> None:
        self.procedure_id = procedure_id
        self.lang = lang
        super().__init__(f"{procedure_id}: no prompt template in {lang!r}")


class UnsetTemplateParameter(ValueError):
    """A placeholder's value is `None`, so the sentence cannot state it."""

    def __init__(self, procedure_id: str, param: str) -> None:
        self.procedure_id = procedure_id
        self.param = param
        super().__init__(f"{procedure_id}: the prompt states {param!r}, which is unset")


class MalformedTemplateFile(ValueError):
    """A packaged template or omissions file is not the shape the bench reads."""


class CompositeTemplate(ValueError):
    """A composite row, which one template cannot state."""

    def __init__(self, procedure_id: str) -> None:
        self.procedure_id = procedure_id
        super().__init__(f"{procedure_id}: a composite row's prompt is not rendered")


def data_dir() -> Traversable:
    """The packaged data directory holding the template and omissions files."""
    return files("denckring_bench").joinpath("data")


def template_path(lang: Lang) -> Traversable:
    """The packaged template file for `lang`."""
    return data_dir().joinpath(f"prompts.{lang}.toml")


def _strings(table: Any, where: str) -> dict[str, str]:
    """`table` as a `str -> non-empty str` mapping, or `MalformedTemplateFile` naming `where`."""
    if not isinstance(table, dict):
        raise MalformedTemplateFile(f"{where}: expected a table, got {type(table).__name__}")
    for key, value in table.items():
        if not isinstance(value, str) or not value:
            raise MalformedTemplateFile(
                f"{where}.{key}: expected a non-empty string, got {value!r}"
            )
    return dict(table)


def parse_templates(text: str, lang: str, where: str) -> dict[str, str]:
    """A template file's text as `procedure_id -> template`; exactly one `[lang]` table."""
    data = tomllib.loads(text)
    if set(data) != {lang}:
        raise MalformedTemplateFile(f"{where}: expected only a [{lang}] table, got {sorted(data)}")
    return _strings(data[lang], f"{where}: {lang}")


def _load(path: Traversable, lang: Lang) -> Mapping[str, str]:
    if not path.is_file():
        return {}
    return parse_templates(path.read_text(encoding="utf-8"), lang, path.name)


@cache
def templates(lang: Lang) -> Mapping[str, str]:
    """Every template in `lang`, by procedure id; empty for a language with no file."""
    return _load(template_path(lang), lang)


def transform_template_path(lang: Lang) -> Traversable:
    """The packaged transform template file for `lang` (spec D9)."""
    return data_dir().joinpath(f"transforms.{lang}.toml")


@cache
def transform_templates(lang: Lang) -> Mapping[str, str]:
    """Every transform template in `lang`, by procedure id; empty for a language with no file."""
    return _load(transform_template_path(lang), lang)


def lipogram_template_path(lang: Lang) -> Traversable:
    """The packaged lipogram template file for `lang` (spec D10)."""
    return data_dir().joinpath(f"lipograms.{lang}.toml")


@cache
def lipogram_templates(lang: Lang) -> Mapping[str, str]:
    """The lipogram suite's template in `lang`, by procedure id; empty for a language with no
    file."""
    return _load(lipogram_template_path(lang), lang)


def lipogram_length_template_path(lang: Lang) -> Traversable:
    """The packaged template file of the lipogram length ladder for `lang` (spec D11 §1)."""
    return data_dir().joinpath(f"lipograms-length.{lang}.toml")


@cache
def lipogram_length_templates(lang: Lang) -> Mapping[str, str]:
    """The length ladder's template in `lang`, by procedure id; empty for a language with no
    file."""
    return _load(lipogram_length_template_path(lang), lang)


def chronogram_template_path(lang: Lang) -> Traversable:
    """The packaged chronogram template file for `lang` (spec D11 §2)."""
    return data_dir().joinpath(f"chronograms.{lang}.toml")


@cache
def chronogram_templates(lang: Lang) -> Mapping[str, str]:
    """The chronogram suite's template in `lang`, by procedure id; empty for a language with no
    file."""
    return _load(chronogram_template_path(lang), lang)


def turns_template_path(lang: Lang) -> Traversable:
    """The packaged turns template file for `lang` (spec D11 §5)."""
    return data_dir().joinpath(f"turns.{lang}.toml")


def parse_turn_templates(text: str, lang: str, where: str) -> dict[str, dict[TurnPart, str]]:
    """A turns template file's text as `procedure_id -> part -> template`: exactly one `[lang]`
    table, holding one table per row with exactly the `TURN_PARTS`."""
    data = tomllib.loads(text)
    if set(data) != {lang} or not isinstance(data[lang], dict):
        raise MalformedTemplateFile(f"{where}: expected only a [{lang}] table, got {sorted(data)}")
    rows: dict[str, dict[TurnPart, str]] = {}
    for pid, table in data[lang].items():
        parts = _strings(table, f"{where}: {lang}.{pid}")
        if sorted(parts) != sorted(TURN_PARTS):
            raise MalformedTemplateFile(
                f"{where}: {lang}.{pid}: expected the parts {sorted(TURN_PARTS)}, got "
                f"{sorted(parts)}"
            )
        rows[pid] = {part: parts[part] for part in TURN_PARTS}
    return rows


@cache
def turn_templates(lang: Lang) -> Mapping[str, Mapping[TurnPart, str]]:
    """The turns suite's templates in `lang`, by procedure id and part; empty for a language
    with no file."""
    path = turns_template_path(lang)
    if not path.is_file():
        return {}
    return parse_turn_templates(path.read_text(encoding="utf-8"), lang, path.name)


def positions_template_path(lang: Lang) -> Traversable:
    """The packaged positions template file for `lang` (spec D11 §6)."""
    return data_dir().joinpath(f"positions.{lang}.toml")


@cache
def positions_templates(lang: Lang) -> Mapping[str, str]:
    """The positions suite's templates in `lang`, by procedure id; empty for a language with no
    file."""
    return _load(positions_template_path(lang), lang)


class Omissions(NamedTuple):
    """Parameters no template states: house-wide, per constraints row, per transform row
    (spec D9) and per lipogram row (spec D10); each maps to its reason."""

    house: Mapping[str, str]
    rows: Mapping[str, Mapping[str, str]]
    #: Omissions of the transform templates (`data/transforms.<lang>.toml`), apart from `rows`,
    #: which explain the constraints hints.
    transforms: Mapping[str, Mapping[str, str]] = {}
    #: Omissions of the lipogram templates (`data/lipograms.<lang>.toml` and the length
    #: ladder's), likewise apart: one row, the same parameters, so one table serves both.
    lipograms: Mapping[str, Mapping[str, str]] = {}
    #: Omissions of the chronogram template (`data/chronograms.<lang>.toml`, spec D11 §2).
    chronogram: Mapping[str, Mapping[str, str]] = {}
    #: Omissions of the positions templates (`data/positions.<lang>.toml`, spec D11 §6).
    positions: Mapping[str, Mapping[str, str]] = {}


def _row_tables(data: dict[str, Any], key: str, where: str) -> dict[str, dict[str, str]]:
    tables = data.get(key, {})
    if not isinstance(tables, dict):
        raise MalformedTemplateFile(f"{where}: {key}: expected a table")
    return {pid: _strings(table, f"{where}: {key}.{pid}") for pid, table in tables.items()}


def parse_omissions(text: str, where: str) -> Omissions:
    """An omissions file's text: a `[house]` table, `[rows.<procedure_id>]` tables,
    `[transforms.<procedure_id>]`, `[lipograms.<procedure_id>]`, `[chronogram.<procedure_id>]`
    and `[positions.<procedure_id>]` tables."""
    data = tomllib.loads(text)
    known = {"house", "rows", "transforms", "lipograms", "chronogram", "positions"}
    if set(data) - known:
        raise MalformedTemplateFile(f"{where}: unexpected tables {sorted(set(data) - known)}")
    return Omissions(
        house=_strings(data.get("house", {}), f"{where}: house"),
        rows=_row_tables(data, "rows", where),
        transforms=_row_tables(data, "transforms", where),
        lipograms=_row_tables(data, "lipograms", where),
        chronogram=_row_tables(data, "chronogram", where),
        positions=_row_tables(data, "positions", where),
    )


@cache
def omissions() -> Omissions:
    """The parameters the templates deliberately leave unstated, with reasons, beyond those
    their published role already excuses (`role_excused`)."""
    path = data_dir().joinpath("prompt_omissions.toml")
    return parse_omissions(path.read_text(encoding="utf-8"), path.name)


#: Where a params field declares its role in the row's published JSON Schema
#: (`describe(...).params`, denckring 0.3.2).
ROLE_KEY = "x-denckring-role"

#: The published roles that excuse a parameter left at its default from every template of the
#: bench (ruling R143): it decides how the checker reads the text, not what the writer is asked
#: to do (`policy`), or `check` never reads it (`apply_only`). A policy's default can still change a
#: verdict, so where the bench relies on one a dedicated test holds it: N+7's `ambiguous_nouns`
#: reads a supplied dictionary strictly by default, held by
#: `test_n_plus_7_reads_its_printed_dictionary_strictly_by_default` in tests/test_transforms.py.
#: Every other role keeps a hand-written reason in
#: `data/prompt_omissions.toml`, because the role alone does not say whether the default is the
#: strict state or whether the template states it: a `leniency` defaults to its strict state
#: (`rhyme_scheme.allow_identical` refuses a word rhyming with itself), a `switch` may default on
#: (`eodermdrome.min_letters` is 2), and a `tolerance` or `budget` bounds what passes. So a new
#: checker parameter of any role but these two fails the gate until the bench states it or lists
#: it with a reason. `task`, `inferred` and `material` are never excused by role either.
EXCUSING_ROLES: frozenset[str] = frozenset({"policy", "apply_only"})


def param_roles(procedure_id: str) -> dict[str, str]:
    """Each parameter of the row mapped to the role its schema publishes (`ROLE_KEY`)."""
    properties: dict[str, Any] = describe(procedure_id).params.get("properties", {})
    return {name: str(field[ROLE_KEY]) for name, field in properties.items() if ROLE_KEY in field}


def role_excused(procedure_id: str) -> frozenset[str]:
    """The row's parameters a template may leave unstated for their published role alone
    (`EXCUSING_ROLES`)."""
    roles = param_roles(procedure_id)
    return frozenset(name for name, role in roles.items() if role in EXCUSING_ROLES)


def unexplained(procedure_id: str, text: str, table: Mapping[str, Mapping[str, str]]) -> list[str]:
    """The row's parameters the template `text` leaves unstated with no excuse: none excused by
    its role (`role_excused`), listed under `[house]`, or listed in `table`, the template's own
    omissions (`omissions().rows` for a constraints template, `.transforms` for a transform
    template, and so on: an entry explains one family of templates and no other)."""
    properties: dict[str, Any] = describe(procedure_id).params.get("properties", {})
    excused = role_excused(procedure_id) | set(omissions().house) | set(table.get(procedure_id, {}))
    return sorted(set(properties) - set(placeholders(text)) - excused)


def template(
    procedure_id: str,
    lang: Lang,
    suite: Suite = "constraints",
    ladder: Ladder = "size",
    part: TurnPart | None = None,
) -> str | None:
    """The row's template in `lang` for `suite` (with the lipogram suite's `length` ladder, that
    ladder's; in the turns suite, its `part`), or `None` if it has none (an empty one counts as
    none). A part is the turns suite's alone, and that suite needs one."""
    if (part is not None) != (suite == "turns"):
        raise ValueError(f"a template part goes with the turns suite, not {suite} part {part}")
    if part is not None:
        return turn_templates(lang).get(procedure_id, {}).get(part) or None
    if ladder == "length":
        suite_placeholders(suite, ladder)  # refuses a length ladder outside the lipogram suite
        return lipogram_length_templates(lang).get(procedure_id) or None
    tables = {
        "constraints": templates,
        "transforms": transform_templates,
        "lipograms": lipogram_templates,
        "chronogram": chronogram_templates,
        "vigilance": templates,
        "positions": positions_templates,
    }
    return tables[suite](lang).get(procedure_id) or None


def placeholders(text: str) -> list[str]:
    """The field names a template uses, in order, repeats included."""
    return [name for _, name, _, _ in Formatter().parse(text) if name is not None]


def show(value: Any) -> str:
    """How a value reads in a sentence: a list or tuple joins with ", ", else `str()`."""
    if isinstance(value, Sequence) and not isinstance(value, str):
        return ", ".join(str(item) for item in value)
    return str(value)


def show_letters(value: str, lang: Lang = "en") -> str:
    """The forbidden letters as the lipogram prompt names them (spec D10, ruling R77): `the
    letter "r"` for one, `any of the letters "e", "t"` for more; each quoted, so a set of letters
    never reads as a word. In German (spec D18) `den Buchstaben „r“` and `einen der Buchstaben
    „e“, „t“`."""
    if lang == "de":
        quoted = ", ".join(f"„{letter}“" for letter in value)
        return f"den Buchstaben {quoted}" if len(value) == 1 else f"einen der Buchstaben {quoted}"
    if lang != "en":
        raise ValueError(f"no letter names for language {lang!r}")
    quoted = ", ".join(f'"{letter}"' for letter in value)
    return f"the letter {quoted}" if len(value) == 1 else f"any of the letters {quoted}"


def show_spelled(value: str, lang: Lang = "en") -> str:
    """A positions target as its prompt shows it (spec D11 §6): its letters one by one,
    space-separated, so each letter reads apart whatever the target's run of letters would
    tokenise as. The same in every language."""
    return " ".join(value)


#: A parameter value's grammatical forms in a language's templates (spec D18, R192): language
#: -> parameter -> value -> format spec -> text. `{unit}` (spec "") is the singular noun,
#: `{unit:pl}` the plural, `{unit:ein}` the accusative with the indefinite article. English has
#: none: its templates use no spec, and render as they always have.
VALUE_FORMS: dict[Lang, dict[str, dict[str, dict[str, str]]]] = {
    "de": {
        "unit": {
            "line": {"": "Zeile", "pl": "Zeilen", "ein": "eine Zeile"},
            "word": {"": "Wort", "pl": "Wörter", "ein": "ein Wort"},
            "letter": {"": "Buchstabe", "pl": "Buchstaben", "ein": "einen Buchstaben"},
            "paragraph": {"": "Absatz", "pl": "Absätze", "ein": "einen Absatz"},
        },
    },
}


class _Forms(str):
    """A value with its grammatical forms: formatted with a spec, it is that spec's form, and an
    unknown spec is refused, never rendered as the raw value."""

    forms: Mapping[str, str]

    def __new__(cls, forms: Mapping[str, str]) -> "_Forms":
        made = super().__new__(cls, forms[""])
        made.forms = forms
        return made

    def __format__(self, spec: str) -> str:
        if spec not in self.forms:
            raise ValueError(f"no form {spec!r} of {str(self)!r}; forms: {sorted(self.forms)}")
        return self.forms[spec]


def value_forms(lang: Lang, name: str, value: Any) -> Mapping[str, str] | None:
    """The forms of parameter `name`'s `value` in `lang`'s templates, or `None` if the parameter
    has none there; `ValueError` for a value the parameter's forms do not cover."""
    by_value = VALUE_FORMS.get(lang, {}).get(name)
    if by_value is None:
        return None
    forms = by_value.get(str(value))
    if forms is None:
        raise ValueError(f"{name}: no {lang} forms for the value {value!r}")
    return forms


def format_specs(text: str) -> list[tuple[str, str]]:
    """Each placeholder of a template with its format spec ("" for none), in order."""
    return [(name, spec or "") for _, name, spec, _ in Formatter().parse(text) if name is not None]


#: How a suite's templates show a parameter where `show` would not do (spec D10: a lipogram
#: prompt names each forbidden letter, never the raw string), given the value and the language.
SUITE_SHOW: dict[Suite, dict[str, Callable[[Any, Lang], str]]] = {
    "lipograms": {"forbidden": show_letters},
    "turns": {"forbidden": show_letters},
    "positions": {"target": show_spelled},
}


def render_hint(
    procedure_id: str,
    lang: Lang,
    params: Mapping[str, Any],
    suite: Suite = "constraints",
    stated: Mapping[str, Any] | None = None,
    ladder: Ladder = "size",
    part: TurnPart | None = None,
) -> str:
    """The row's template in `lang` for `suite` (and `ladder`, or the turns suite's `part`)
    filled from `params` validated as `check` would, and from `stated` for the suite's own
    placeholders (`suite_placeholders`)."""
    procedure = get(procedure_id)  # an unknown id raises `UnknownProcedure`, as `check` does
    if procedure_id in COMPOSITES:
        raise CompositeTemplate(procedure_id)
    own = suite_placeholders(suite, ladder)
    text = template(procedure_id, lang, suite, ladder, part)
    if text is None:
        raise NoPromptTemplate(procedure_id, lang)
    stated = stated or {}
    if extra := sorted(set(stated) - own):
        raise ValueError(f"{procedure_id}: {extra} are no placeholders the {suite} suite states")
    values = dict(procedure.parse_params(dict(params)))
    shown = SUITE_SHOW.get(suite, {})
    filled: dict[str, str] = {}
    for name in placeholders(text):
        if name in own:
            if stated.get(name) is None:
                raise UnsetTemplateParameter(procedure_id, name)
            filled[name] = show(stated[name])
            continue
        if values.get(name) is None:
            raise UnsetTemplateParameter(procedure_id, name)
        forms = value_forms(lang, name, values[name])
        if forms is not None:
            filled[name] = _Forms(forms)
        elif name in shown:
            filled[name] = shown[name](values[name], lang)
        else:
            filled[name] = show(values[name])
    return text.format(**filled)
