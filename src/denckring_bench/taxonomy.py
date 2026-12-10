"""The failure taxonomy: every `violation.rule` a pool row can emit, mapped to a class (spec D5).

The transform suite's rows (spec D9) are read too (`transform_rules`, ruling R71): the rules
only they emit form the class `transcription`; a rule a pool row emits as well keeps its
constraints class. The lipogram suite's row (spec D10) is read in its own right too
(`lipogram_rules`), so its rules stay mapped even if the row ever leaves the constraints pool;
so are the chronogram suite's (spec D11 §2, `chronogram_rules`), the vigilance suite's (§3,
`vigilance_rules`), the turns suite's (§5, `turns_rules`) and the positions suite's (§6,
`positions_rules`).

What a row can emit is what denckring publishes: `denckring.rules(procedure_id)`, the rule
vocabulary each row declares (since 0.4.0, ADR 0059; under its stability promise, and upstream
proves every declared rule emittable and every emitted one declared). The bench no longer reads
checker source. The mapping from rule to class stays the bench's own, kept in
`data/failure_classes.toml` with a one-line definition per class, and is re-checked against every
`denckring` release (CONTRIBUTING.md). Upstream's `rule_categories` is its own classification
and is not used for the bench's classes (the bench's differ in grain, and `wrong_letter` and
`missing_letter` change category by row there).

A published vocabulary is per row, declared where the row's call reaches a rule, so it can be
narrower than the old source scan: `sestina` (a `quenina` of fixed size) no longer lists
`invalid_size`, which only
shared code could emit for it. The mapping dropped that entry (no pool or suite row publishes it).

`failure_class` never raises: a rule the mapping lacks (a result from another `denckring`
release) is counted under `UNMAPPED`, visibly, rather than dropped.
"""

import hashlib
import tomllib
from collections.abc import Callable, Iterable
from functools import cache

from denckring import Lang
from denckring import rules as published_rules
from pydantic import BaseModel, ConfigDict

from denckring_bench.chronograms import chronogram_rows
from denckring_bench.levels import ABOVE_WORD_CEILING, BELOW_WORD_FLOOR
from denckring_bench.lipograms import lipogram_rows
from denckring_bench.mint import mintable_pool
from denckring_bench.positions import positions_rows
from denckring_bench.templates import MalformedTemplateFile, data_dir
from denckring_bench.tiers import Exclusion, Row
from denckring_bench.transforms import transform_rows
from denckring_bench.turns import turns_rows
from denckring_bench.vigilance import vigilance_rows

#: The class a rule absent from the mapping is counted under.
UNMAPPED = "unmapped"

#: The class a failed scored report with no violations at all is counted under.
UNCLASSIFIED = "unclassified"

#: Rules the bench itself emits, not any checker: the word floor (plan Task C, ruling R46; not
#: `too_short`, which eodermdrome already emits for a text under two letters) and the lipogram
#: length ladder's ceiling (spec D11 §1).
BENCH_RULES: frozenset[str] = frozenset({BELOW_WORD_FLOOR, ABOVE_WORD_CEILING})


class FailureClass(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    #: One line.
    definition: str
    rules: tuple[str, ...]


def parse_classes(text: str, where: str) -> tuple[FailureClass, ...]:
    """The classes in a `failure_classes.toml`, each rule in exactly one class."""
    try:
        table = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise MalformedTemplateFile(f"{where}: {error}") from error
    classes = table.get("class")
    if not isinstance(classes, dict) or not classes:
        raise MalformedTemplateFile(f"{where}: expected a non-empty [class.<name>] table")
    out: list[FailureClass] = []
    owner: dict[str, str] = {}
    for name, body in classes.items():
        if not isinstance(body, dict) or set(body) != {"definition", "rules"}:
            raise MalformedTemplateFile(f"{where}: [class.{name}] needs definition and rules")
        definition, rules = body["definition"], body["rules"]
        if not isinstance(definition, str) or not definition.strip() or "\n" in definition:
            raise MalformedTemplateFile(f"{where}: [class.{name}] definition must be one line")
        if not isinstance(rules, list) or not all(isinstance(r, str) and r for r in rules):
            raise MalformedTemplateFile(f"{where}: [class.{name}] rules must be strings")
        if name in (UNMAPPED, UNCLASSIFIED):
            raise MalformedTemplateFile(f"{where}: {name!r} is reserved")
        for rule in rules:
            if rule in owner:
                raise MalformedTemplateFile(
                    f"{where}: {rule!r} is in both {owner[rule]!r} and {name!r}"
                )
            owner[rule] = name
        out.append(FailureClass(name=name, definition=definition, rules=tuple(rules)))
    return tuple(out)


def _classes_file() -> str:
    return data_dir().joinpath("failure_classes.toml").read_text(encoding="utf-8")


@cache
def failure_classes() -> tuple[FailureClass, ...]:
    """The packaged failure classes, in file order."""
    return parse_classes(_classes_file(), "failure_classes.toml")


def version_of(text: str) -> str:
    """A mapping file's version: the first 16 hex digits of its UTF-8 SHA-256."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@cache
def taxonomy_version() -> str:
    """The packaged mapping's version. Class counts compare only across equal versions."""
    return version_of(_classes_file())


@cache
def _class_of() -> dict[str, str]:
    return {rule: c.name for c in failure_classes() for rule in c.rules}


def failure_class(rule: str) -> str:
    """The class of `rule`; `UNMAPPED` for a rule the mapping lacks."""
    return _class_of().get(rule, UNMAPPED)


def mapped_rules() -> frozenset[str]:
    """Every rule the mapping names."""
    return frozenset(_class_of())


def emittable_rules(procedure_ids: Iterable[str]) -> dict[str, frozenset[str]]:
    """Per procedure id, the rules its checker publishes (`denckring.rules`, since 0.4.0)."""
    return {pid: frozenset(published_rules(pid)) for pid in procedure_ids}


def suite_rules(
    rows: Callable[[Lang], tuple[list[Row], list[Exclusion]]], lang: Lang
) -> frozenset[str]:
    """Every rule the rows `rows(lang)` gives can emit (see `emittable_rules`): each suite's
    rows read in their own right, as R71 reads the transform rows, not only because a row
    is also in the pool."""
    found = emittable_rules(r.procedure_id for r in rows(lang)[0])
    return frozenset(r for rules in found.values() for r in rules)


def pool_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule a row of the mintable pool in `lang` can emit."""
    return suite_rules(mintable_pool, lang)


def transform_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule a transform row in `lang` can emit (spec D9, ruling R71)."""
    return suite_rules(transform_rows, lang)


def lipogram_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule the lipogram suite's row in `lang` can emit (spec D10)."""
    return suite_rules(lipogram_rows, lang)


def chronogram_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule the chronogram suite's row in `lang` can emit (spec D11 §2)."""
    return suite_rules(chronogram_rows, lang)


def turns_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule the turns suite's row in `lang` can emit (spec D11 §5)."""
    return suite_rules(turns_rows, lang)


def vigilance_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule the vigilance suite's rows in `lang` can emit (spec D11 §3)."""
    return suite_rules(vigilance_rows, lang)


def positions_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule the positions suite's rows in `lang` can emit (spec D11 §6)."""
    return suite_rules(positions_rows, lang)
