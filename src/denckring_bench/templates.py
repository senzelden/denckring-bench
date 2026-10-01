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

Parameters a template deliberately leaves unstated are listed, each with its reason, in
`data/prompt_omissions.toml` (`omissions()`); a test holds every row's parameters to "stated or
listed".

The transform suite (spec D9) has its own templates, `data/transforms.<lang>.toml`, one per
transform row, rendered by the same rule (`render_hint(..., suite="transforms")`). They live
apart so the constraints templates, and the version pinned to their hash, never move with them.
"""

import tomllib
from collections.abc import Mapping, Sequence
from functools import cache
from importlib.resources import files
from importlib.resources.abc import Traversable
from string import Formatter
from typing import Any, Literal, NamedTuple, get_args

from denckring.core.protocol import Lang
from denckring.core.registry import get

#: The benchmark's suites (spec D9): constrained writing, and rewriting a given source text.
Suite = Literal["constraints", "transforms"]
SUITES: tuple[Suite, ...] = get_args(Suite)

#: Rows whose prompt cannot be one template: `multiple_constraint` would need each named
#: constraint's own hint rendered from its `constraint_params`.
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


class Omissions(NamedTuple):
    """Parameters no template states: house-wide, per constraints row, and per transform row
    (spec D9); each maps to its reason."""

    house: Mapping[str, str]
    rows: Mapping[str, Mapping[str, str]]
    #: Omissions of the transform templates (`data/transforms.<lang>.toml`), apart from `rows`,
    #: which explain the constraints hints.
    transforms: Mapping[str, Mapping[str, str]] = {}


def _row_tables(data: dict[str, Any], key: str, where: str) -> dict[str, dict[str, str]]:
    tables = data.get(key, {})
    if not isinstance(tables, dict):
        raise MalformedTemplateFile(f"{where}: {key}: expected a table")
    return {pid: _strings(table, f"{where}: {key}.{pid}") for pid, table in tables.items()}


def parse_omissions(text: str, where: str) -> Omissions:
    """An omissions file's text: a `[house]` table, `[rows.<procedure_id>]` tables and
    `[transforms.<procedure_id>]` tables."""
    data = tomllib.loads(text)
    known = {"house", "rows", "transforms"}
    if set(data) - known:
        raise MalformedTemplateFile(f"{where}: unexpected tables {sorted(set(data) - known)}")
    return Omissions(
        house=_strings(data.get("house", {}), f"{where}: house"),
        rows=_row_tables(data, "rows", where),
        transforms=_row_tables(data, "transforms", where),
    )


@cache
def omissions() -> Omissions:
    """The parameters the templates deliberately leave unstated, with reasons."""
    path = data_dir().joinpath("prompt_omissions.toml")
    return parse_omissions(path.read_text(encoding="utf-8"), path.name)


def template(procedure_id: str, lang: Lang, suite: Suite = "constraints") -> str | None:
    """The row's template in `lang` for `suite`, or `None` if it has none (an empty one counts
    as none)."""
    table = templates(lang) if suite == "constraints" else transform_templates(lang)
    return table.get(procedure_id) or None


def placeholders(text: str) -> list[str]:
    """The field names a template uses, in order, repeats included."""
    return [name for _, name, _, _ in Formatter().parse(text) if name is not None]


def show(value: Any) -> str:
    """How a value reads in a sentence: a list or tuple joins with ", ", else `str()`."""
    if isinstance(value, Sequence) and not isinstance(value, str):
        return ", ".join(str(item) for item in value)
    return str(value)


def render_hint(
    procedure_id: str, lang: Lang, params: Mapping[str, Any], suite: Suite = "constraints"
) -> str:
    """The row's template in `lang` for `suite` filled from `params` validated as `check`
    would."""
    procedure = get(procedure_id)  # an unknown id raises `UnknownProcedure`, as `check` does
    if procedure_id in COMPOSITES:
        raise CompositeTemplate(procedure_id)
    text = template(procedure_id, lang, suite)
    if text is None:
        raise NoPromptTemplate(procedure_id, lang)
    values = dict(procedure.parse_params(dict(params)))
    filled: dict[str, str] = {}
    for name in placeholders(text):
        if values.get(name) is None:
            raise UnsetTemplateParameter(procedure_id, name)
        filled[name] = show(values[name])
    return text.format(**filled)
