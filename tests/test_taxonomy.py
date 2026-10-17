"""The failure taxonomy (spec D5): the mapping covers exactly the rules the pool's rows publish
(`denckring.rules`, since 0.4.0), and the published vocabulary holds for what the checkers emit."""

from functools import cache

import pytest
from denckring import Lang, check
from denckring import rules as upstream_rules

from denckring_bench import manifest, taxonomy
from denckring_bench.chronograms import chronogram_rows
from denckring_bench.levels import ABOVE_WORD_CEILING, BELOW_WORD_FLOOR, LengthVerdict
from denckring_bench.lipograms import FORBIDDEN_LETTER, lipogram_rows
from denckring_bench.mint import mintable_pool
from denckring_bench.taxonomy import (
    BENCH_RULES,
    UNCLASSIFIED,
    UNMAPPED,
    chronogram_rules,
    emittable_rules,
    failure_class,
    failure_classes,
    lipogram_rules,
    mapped_rules,
    parse_classes,
    pool_rules,
    positions_rules,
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
def _pool_ids(lang: Lang = "en") -> tuple[str, ...]:
    rows, _ = mintable_pool(lang)
    return tuple(r.procedure_id for r in rows)


# --- the guard ------------------------------------------------------------------------------


#: The languages with a pool and suites (spec D18).
LANGS: tuple[Lang, ...] = ("en", "de")


@pytest.mark.parametrize("lang", LANGS)
def test_every_rule_the_pool_can_emit_is_mapped(lang: Lang) -> None:
    unmapped = (pool_rules(lang) | BENCH_RULES) - mapped_rules()
    assert not unmapped, f"add to data/failure_classes.toml: {sorted(unmapped)}"


@pytest.mark.parametrize("lang", LANGS)
def test_every_rule_a_headline_suite_can_emit_is_mapped_in_every_language(lang: Lang) -> None:
    """Spec D18: the five headline suites' rows in each language, each suite read in its own
    right."""
    for rules in (pool_rules, lipogram_rules, chronogram_rules, vigilance_rules):
        found = rules(lang)
        assert found, (rules.__name__, lang)
        unmapped = found - mapped_rules()
        assert not unmapped, f"{rules.__name__}({lang}): add {sorted(unmapped)}"


def test_every_rule_a_transform_row_can_emit_is_mapped() -> None:
    """Ruling R71: the transform suite's rules are classified too."""
    unmapped = transform_rules("en") - mapped_rules()
    assert not unmapped, f"add to data/failure_classes.toml: {sorted(unmapped)}"


@pytest.mark.parametrize("lang", LANGS)
def test_every_rule_the_lipogram_row_can_emit_is_mapped(lang: Lang) -> None:
    """The lipogram suite's rules are classified in their own right (spec D10), whatever the
    constraints pool holds; `mean_forbidden_hits` counts `forbidden_letter` among them."""
    rules = lipogram_rules(lang)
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


@pytest.mark.parametrize("lang", LANGS)
def test_the_published_vocabulary_misses_no_rule_a_golden_case_emits(lang: Lang) -> None:
    # The cross-check: a row's published rules must not under-approximate what its checker does.
    suites = [*transform_rows(lang)[0], *lipogram_rows(lang)[0], *chronogram_rows(lang)[0]]
    ids = tuple(dict.fromkeys(_pool_ids(lang) + tuple(r.procedure_id for r in suites)))
    published = emittable_rules(ids)
    seen: set[str] = set()
    for case in met_cases(lang):
        if case.procedure not in ids:
            continue
        report = check(case.procedure, case.text, lang=lang, **dict(case.params))
        for violation in report.violations:
            seen.add(violation.rule)
            assert violation.rule in published[case.procedure], (case.procedure, violation.rule)
    assert seen, "no golden case of a pool row failed; the cross-check checks nothing"


def test_a_rows_rules_are_the_ones_denckring_publishes() -> None:
    assert emittable_rules(["lipogram"]) == {"lipogram": frozenset(upstream_rules("lipogram"))}
    assert emittable_rules(["lipogram"])["lipogram"]


def test_a_rule_a_row_newly_publishes_is_named_unmapped(monkeypatch: pytest.MonkeyPatch) -> None:
    # Red-proof of the guard: pool_rules follows the published vocabulary, so a release that adds
    # a rule shows up in the set the unmapped-rule guard subtracts the mapping from.
    monkeypatch.setattr(taxonomy, "published_rules", lambda pid: ("brand_new_rule",))
    assert pool_rules("en") == {"brand_new_rule"}
    assert pool_rules("en") - mapped_rules() == {"brand_new_rule"}


def test_a_rule_no_row_publishes_any_more_is_stale(monkeypatch: pytest.MonkeyPatch) -> None:
    # Red-proof of the other half: drop a rule from every vocabulary and it is no longer emitted.
    monkeypatch.setattr(
        taxonomy,
        "published_rules",
        lambda pid: tuple(r for r in upstream_rules(pid) if r != "forbidden_letter"),
    )
    assert "forbidden_letter" in mapped_rules() - pool_rules("en")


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
