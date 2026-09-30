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
own parameters, and no composite is in the pool (ruling R19 is not carried over).
"""

import tomllib
from collections.abc import Mapping, Sequence
from functools import cache
from importlib.resources import files
from importlib.resources.abc import Traversable
from string import Formatter
from typing import Any

from denckring.core.protocol import Lang
from denckring.core.registry import get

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


class CompositeTemplate(ValueError):
    """A composite row, which one template cannot state."""

    def __init__(self, procedure_id: str) -> None:
        self.procedure_id = procedure_id
        super().__init__(f"{procedure_id}: a composite row's prompt is not rendered")


def template_path(lang: Lang) -> Traversable:
    """The packaged template file for `lang`."""
    return files("denckring_bench").joinpath("data", f"prompts.{lang}.toml")


@cache
def templates(lang: Lang) -> Mapping[str, str]:
    """Every template in `lang`, by procedure id; empty for a language with no file."""
    path = template_path(lang)
    if not path.is_file():
        return {}
    table: dict[str, str] = tomllib.loads(path.read_text(encoding="utf-8"))[lang]
    return table


def template(procedure_id: str, lang: Lang) -> str | None:
    """The row's template in `lang`, or `None` if it has none (an empty one counts as none)."""
    return templates(lang).get(procedure_id) or None


def placeholders(text: str) -> list[str]:
    """The field names a template uses, in order, repeats included."""
    return [name for _, name, _, _ in Formatter().parse(text) if name is not None]


def show(value: Any) -> str:
    """How a value reads in a sentence: a list or tuple joins with ", ", else `str()`."""
    if isinstance(value, Sequence) and not isinstance(value, str):
        return ", ".join(str(item) for item in value)
    return str(value)


def render_hint(procedure_id: str, lang: Lang, params: Mapping[str, Any]) -> str:
    """The row's template in `lang` filled from `params` validated as `check` would."""
    if procedure_id in COMPOSITES:
        raise CompositeTemplate(procedure_id)
    text = template(procedure_id, lang)
    if text is None:
        raise NoPromptTemplate(procedure_id, lang)
    values = dict(get(procedure_id).parse_params(dict(params)))
    filled: dict[str, str] = {}
    for name in placeholders(text):
        if values.get(name) is None:
            raise UnsetTemplateParameter(procedure_id, name)
        filled[name] = show(values[name])
    return text.format(**filled)
