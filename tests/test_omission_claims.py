"""A reason in `prompt_omissions.toml` that says a row "is not drawn" must name a row nothing
draws (ruling R147): such a reason excuses a strict default the template does not state, and it
goes stale the day a pool or a suite starts drawing the row."""

import re
from collections.abc import Callable, Iterator, Mapping

from denckring import Lang

from denckring_bench.chronograms import chronogram_rows
from denckring_bench.lipograms import lipogram_rows
from denckring_bench.mint import mintable_pool
from denckring_bench.positions import positions_rows
from denckring_bench.templates import Omissions, omissions, parse_omissions
from denckring_bench.tiers import Exclusion, Row
from denckring_bench.transforms import transform_rows
from denckring_bench.turns import turns_rows
from denckring_bench.vigilance import vigilance_rows

#: The claim as the file words it: "<row> is not drawn" (or "isn't drawn").
CLAIM = re.compile(r"\b([a-z][a-z0-9_]*) (?:is not|isn't) drawn\b")

_SOURCES: tuple[Callable[[Lang], tuple[list[Row], list[Exclusion]]], ...] = (
    lambda lang: (mintable_pool(lang)[0], []),
    vigilance_rows,
    transform_rows,
    lambda lang: lipogram_rows(lang, "size"),
    lambda lang: lipogram_rows(lang, "length"),
    chronogram_rows,
    turns_rows,
    positions_rows,
)


def drawn_rows(lang: Lang = "en") -> set[str]:
    """Every procedure the pool or any suite draws."""
    return {row.procedure_id for source in _SOURCES for row in source(lang)[0]}


def _tables(listed: Omissions) -> Iterator[tuple[str, Mapping[str, str]]]:
    yield "house", listed.house
    for key in ("rows", "transforms", "lipograms", "chronogram", "positions"):
        for pid, table in getattr(listed, key).items():
            yield f"{key}.{pid}", table


def not_drawn_claims(listed: Omissions) -> list[tuple[str, str]]:
    """(entry, row) for every reason that claims a row is not drawn."""
    return [
        (f"{where}.{name}", match.group(1))
        for where, table in _tables(listed)
        for name, reason in table.items()
        for match in CLAIM.finditer(reason)
    ]


def false_claims(listed: Omissions, drawn: set[str]) -> list[str]:
    """The entries that say a row is not drawn when `drawn` holds it."""
    return sorted(f"{entry}: {row}" for entry, row in not_drawn_claims(listed) if row in drawn)


def test_every_not_drawn_claim_names_a_row_nothing_draws() -> None:
    listed = omissions()
    assert not_drawn_claims(listed), "the claim phrase no longer matches the file's wording"
    assert not false_claims(listed, drawn_rows())


def test_the_guard_names_a_row_a_suite_draws() -> None:
    """Red-proof: pretend blank_verse is drawn and the entry that says otherwise is named."""
    listed = omissions()
    assert "blank_verse" not in drawn_rows()
    named = false_claims(listed, drawn_rows() | {"blank_verse"})
    assert "rows.blank_verse.feminine_ending: blank_verse" in named
    assert all(entry.endswith(": blank_verse") for entry in named), named


def test_the_claim_phrase_reads_both_wordings() -> None:
    text = (
        '[rows.a]\nx = "a is not drawn (why)"\n[rows.b]\ny = "b isn\'t drawn"\n'
        '[rows.c]\nz = "c is drawn"\n'
    )
    claims = not_drawn_claims(parse_omissions(text, "f"))
    assert claims == [("rows.a.x", "a"), ("rows.b.y", "b")]
