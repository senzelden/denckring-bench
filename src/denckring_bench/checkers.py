"""The checker version of every row a run draws (spec D17, ruling R183).

A suite's fingerprint pins these, not package versions: denckring bumps a row's
`checker_version` whenever a change can move `satisfied`, `score` or the set of rules on some
text (ADR 0061), so a release that moves none of a suite's rows leaves its fingerprint alone.

The map follows how denckring fills `Report.provenance.checkers` (`Procedure._checkers`): the
row itself, and every row reachable from its delegates through the static `composes`. A
`multiple_constraint`'s delegates are dynamic (the entries of its `constraints` param), so
they are read from the instance, as upstream's `_composed_ids` does.
"""

from collections.abc import Iterable

from denckring import describe, get

from denckring_bench.composition import Task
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


def checker_versions(tasks: Iterable[Task]) -> dict[str, int]:
    """Each row the tasks name, and each row it delegates to, transitively: its version."""
    found: dict[str, int] = {}
    for task in tasks:
        for part in task_parts(task):
            _with_delegates(part.procedure_id, found)
            for delegate in _dynamic_delegates(part):
                _with_delegates(delegate, found)
    return dict(sorted(found.items()))
