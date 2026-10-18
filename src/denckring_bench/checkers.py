"""The checker version of every row a run draws (spec D17, ruling R183).

A suite's fingerprint pins these, not package versions: denckring bumps a row's
`checker_version` whenever a change can move `satisfied`, `score` or the set of rules on some
text (ADR 0061), so a release that moves none of a suite's rows leaves its fingerprint alone.

The map follows how denckring fills `Report.provenance.checkers` (`Procedure._checkers`): the
row itself, and every row reachable from its delegates through the static `composes`. A
`multiple_constraint`'s delegates are dynamic (the entries of its `constraints` param), so
they are read from the instance, as upstream's `_composed_ids` does.

A `--compose` run's seed draws a few of the rows its composites may hold, so the map also names
every row the suite can draw (`suite_rows`, ruling R196): its seeds pool under one fingerprint.
"""

from collections.abc import Collection, Iterable

from denckring import describe, get

from denckring_bench.composition import Task, eligible_rows
from denckring_bench.levels import Level
from denckring_bench.mint import Instance
from denckring_bench.run import task_parts


def _with_delegates(pid: str, into: dict[str, int]) -> None:
    if pid in into:
        return
    into[pid] = describe(pid).checker_version
    for delegate in get(pid).composes:
        _with_delegates(delegate, into)


def _dynamic_delegates(part: Instance) -> list[str]:
    """The rows a `multiple_constraint` instance names in its entries; none for other rows."""
    if part.procedure_id != "multiple_constraint":
        return []
    return [str(entry["id"]) for entry in part.params.get("constraints", [])]


def suite_rows(compose: int, level: Level, rows: Collection[str]) -> list[str]:
    """The rows a run composing `compose` rows at a time from `rows` can draw beyond those its
    seed drew (ruling R196): a composite's, at `level`; none for a run that does not compose."""
    return eligible_rows(compose, level, rows) if compose != 1 else []


def checker_versions(tasks: Iterable[Task], drawable: Iterable[str] = ()) -> dict[str, int]:
    """Each row the tasks name, each row in `drawable` (`suite_rows`), and each row one of
    them delegates to, transitively: its version."""
    found: dict[str, int] = {}
    for pid in drawable:
        _with_delegates(pid, found)
    for task in tasks:
        for part in task_parts(task):
            _with_delegates(part.procedure_id, found)
            for delegate in _dynamic_delegates(part):
                _with_delegates(delegate, found)
    return dict(sorted(found.items()))
