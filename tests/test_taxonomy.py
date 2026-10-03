"""The failure taxonomy (spec D5): the mapping covers exactly what the pool can emit, and the scan
that says what the pool can emit follows how checkers build their rules."""

from functools import cache

import pytest
from denckring import check

from denckring_bench import manifest, taxonomy
from denckring_bench.chronograms import chronogram_rows
from denckring_bench.levels import ABOVE_WORD_CEILING, BELOW_WORD_FLOOR, LengthVerdict
from denckring_bench.lipograms import FORBIDDEN_LETTER, lipogram_rows
from denckring_bench.mint import mintable_pool
from denckring_bench.taxonomy import (
    BENCH_RULES,
    UNCLASSIFIED,
    UNMAPPED,
    UnresolvedRule,
    chronogram_rules,
    emittable_rules,
    failure_class,
    failure_classes,
    lipogram_rules,
    mapped_rules,
    parse_classes,
    pool_rules,
    positions_rules,
    scan_sources,
    taxonomy_version,
    transform_rules,
    turns_rules,
    version_of,
    vigilance_rules,
)
from denckring_bench.templates import MalformedTemplateFile
from denckring_bench.tiers import met_cases
from denckring_bench.transforms import transform_rows


@cache
def _pool_ids() -> tuple[str, ...]:
    rows, _ = mintable_pool("en")
    return tuple(r.procedure_id for r in rows)


# --- the guard ------------------------------------------------------------------------------


def test_every_rule_the_pool_can_emit_is_mapped() -> None:
    unmapped = (pool_rules("en") | BENCH_RULES) - mapped_rules()
    assert not unmapped, f"add to data/failure_classes.toml: {sorted(unmapped)}"


def test_every_rule_a_transform_row_can_emit_is_mapped() -> None:
    """Ruling R71: the transform suite's rules are classified too."""
    unmapped = transform_rules("en") - mapped_rules()
    assert not unmapped, f"add to data/failure_classes.toml: {sorted(unmapped)}"


def test_every_rule_the_lipogram_row_can_emit_is_mapped() -> None:
    """The lipogram suite's rules are classified in their own right (spec D10), whatever the
    constraints pool holds; `mean_forbidden_hits` counts `forbidden_letter` among them."""
    rules = lipogram_rules("en")
    assert FORBIDDEN_LETTER in rules
    unmapped = rules - mapped_rules()
    assert not unmapped, f"add to data/failure_classes.toml: {sorted(unmapped)}"


def test_every_mapped_rule_can_still_be_emitted() -> None:
    emitted = pool_rules("en") | transform_rules("en") | lipogram_rules("en")
    emitted |= chronogram_rules("en") | vigilance_rules("en") | turns_rules("en")
    emitted |= positions_rules("en")
    stale = mapped_rules() - emitted - BENCH_RULES
    assert not stale, f"no pool or suite row emits these any more: {sorted(stale)}"


def test_the_transcription_class_holds_only_transform_rules() -> None:
    """R71 left the constraints mapping as it was: the transform rules no pool row emits are
    `transcription`, and a rule both emit keeps its constraints class."""
    (transcription,) = [c for c in failure_classes() if c.name == "transcription"]
    only_transforms = transform_rules("en") - pool_rules("en")
    assert set(transcription.rules) == only_transforms


def test_the_scan_misses_no_rule_a_golden_case_emits() -> None:
    # The cross-check: the static scan must not under-approximate what the checkers do.
    suites = [*transform_rows("en")[0], *lipogram_rows("en")[0], *chronogram_rows("en")[0]]
    ids = tuple(dict.fromkeys(_pool_ids() + tuple(r.procedure_id for r in suites)))
    scanned = emittable_rules(ids)
    seen: set[str] = set()
    for case in met_cases("en"):
        if case.procedure not in ids:
            continue
        report = check(case.procedure, case.text, lang="en", **dict(case.params))
        for violation in report.violations:
            seen.add(violation.rule)
            assert violation.rule in scanned[case.procedure], (case.procedure, violation.rule)
    assert seen, "no golden case of a pool row failed; the cross-check checks nothing"


def test_the_window_rules_are_defined_once() -> None:
    # The rules the aggregates emit for a missed floor (R46) or a length rung's ceiling (spec
    # D11 §1) are the length verdict's, the ones the taxonomy classifies as the bench's own,
    # and each is a length failure.
    assert frozenset({BELOW_WORD_FLOOR, ABOVE_WORD_CEILING}) == taxonomy.BENCH_RULES
    assert LengthVerdict(words=1, floor=2, met=False, ceiling=3).rule is BELOW_WORD_FLOOR
    assert LengthVerdict(words=4, floor=2, met=False, ceiling=3).rule is ABOVE_WORD_CEILING
    assert LengthVerdict(words=3, floor=2, met=True, ceiling=3).rule is None
    assert "BELOW_WORD_FLOOR" not in vars(manifest), "the aggregates take the verdict's rule"
    assert failure_class(BELOW_WORD_FLOOR) == failure_class(ABOVE_WORD_CEILING) == "length"


def test_bench_rules_are_classified() -> None:
    assert failure_class("below_word_floor") == "length"
    assert all(failure_class(r) != UNMAPPED for r in BENCH_RULES)


def test_the_bench_floor_rule_is_no_checker_rule() -> None:
    # Ruling R46: a checker's rule of the same name would be counted as the bench's floor.
    assert not BENCH_RULES & pool_rules("en")


def test_the_taxonomy_version_is_the_mapping_file_hash() -> None:
    text = taxonomy._classes_file()
    assert taxonomy_version() == version_of(text)
    assert version_of(text + "\n") != version_of(text)


def test_a_row_without_readable_source_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(taxonomy, "_load", lambda name: None)
    with pytest.raises(UnresolvedRule, match="no readable source"):
        emittable_rules(["lipogram"])


def test_each_class_has_a_one_line_definition_and_rules() -> None:
    classes = failure_classes()
    assert classes
    for c in classes:
        assert c.definition.strip() and "\n" not in c.definition
        assert c.rules


def test_an_unknown_rule_is_counted_as_unmapped() -> None:
    assert failure_class("no_such_rule_anywhere") == UNMAPPED


# --- the mapping file -----------------------------------------------------------------------

GOOD = """
[class.a]
definition = "One line."
rules = ["x", "y"]
"""


def test_parse_classes_reads_a_class() -> None:
    (c,) = parse_classes(GOOD, "t")
    assert (c.name, c.definition, c.rules) == ("a", "One line.", ("x", "y"))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[class.a]\ndefinition = 'x'\n",
        '[class.a]\ndefinition = """two\nlines"""\nrules = ["x"]\n',
        "[class.a]\ndefinition = ''\nrules = ['x']\n",
        "[class.a]\ndefinition = 'x'\nrules = [1]\n",
        GOOD + "[class.b]\ndefinition = 'z'\nrules = ['y']\n",
        f"[class.{UNMAPPED}]\ndefinition = 'x'\nrules = ['x']\n",
        f"[class.{UNCLASSIFIED}]\ndefinition = 'x'\nrules = ['x']\n",
        "not toml [",
    ],
    ids=[
        "empty",
        "no-rules",
        "two-lines",
        "blank",
        "non-string",
        "twice",
        "unmapped",
        "unclassified",
        "toml",
    ],
)
def test_parse_classes_refuses_a_malformed_file(text: str) -> None:
    with pytest.raises(MalformedTemplateFile):
        parse_classes(text, "t")


# --- the scan -------------------------------------------------------------------------------

PROC = "denckring.procedures.fake"
CORE = "denckring.core.fake"


def test_scan_reads_literals_fstrings_conditionals_and_loops() -> None:
    source = """
def check(flag, x):
    Violation(rule="plain")
    Violation("positional")
    for edge, _ in (("initial", 1), ("final", 2)):
        Violation(rule=f"wrong_{edge}")
    local = "a" if flag else "b"
    Violation(rule=local)
    Violation(rule=CONSTANT)
CONSTANT = "module_level"
"""
    assert scan_sources({PROC: source}) == {
        "plain",
        "positional",
        "wrong_initial",
        "wrong_final",
        "a",
        "b",
        "module_level",
    }


def test_scan_follows_a_helper_parameter_to_its_call_sites() -> None:
    helper = """
def report(text, rule, other="dflt"):
    Violation(rule=rule)
    Violation(rule=other)
def unused(rule):
    Violation(rule="never_called")
"""
    proc = """
def check(text):
    report(text, "by_position")
    report(text, rule="by_keyword", other="given")
"""
    assert scan_sources({PROC: proc, CORE: helper}) == {
        "by_position",
        "by_keyword",
        "given",
        "dflt",
    }


def test_scan_counts_a_shared_class_only_when_reached() -> None:
    helper = """
class Used:
    def method(self):
        Violation(rule="from_class")
class Unused:
    def method(self):
        Violation(rule="dead")
"""
    assert scan_sources({PROC: "Used", CORE: helper}) == {"from_class"}


def test_scan_follows_an_aliased_violation() -> None:
    source = "from denckring.core.protocol import Violation as V\nV(rule='aliased')\n"
    assert scan_sources({PROC: source}) == {"aliased"}


@pytest.mark.parametrize(
    "source",
    [
        "Violation(rule=make())",
        "Violation(**kwargs)",
        "a, b = 'x', 'y'\nViolation(rule=a)",
        "def f():\n    r = 'x'\n    r += 'y'\n    Violation(rule=r)",
        "Violation(rule=nowhere)",
        "for r in RULES:\n    Violation(rule=r)",
        "Violation.model_validate({'rule': 'x'})",
        "v.model_copy(update={'rule': 'x'})",
    ],
    ids=["call", "kwargs", "unpack", "augassign", "unbound", "loop", "validate", "copy"],
)
def test_scan_refuses_what_it_cannot_resolve(source: str) -> None:
    with pytest.raises(UnresolvedRule):
        scan_sources({PROC: source})


def test_scan_refuses_a_relative_import_it_cannot_follow() -> None:
    with pytest.raises(UnresolvedRule):
        taxonomy._imports(taxonomy._parse(PROC, "from .x import y", PROC))


def test_scan_refuses_a_helper_reached_only_by_reference() -> None:
    helper = "def report(rule):\n    Violation(rule=rule)\n"
    with pytest.raises(UnresolvedRule):
        scan_sources({PROC: "callbacks = [report]", CORE: helper})
