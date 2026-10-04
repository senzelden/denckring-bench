"""What a `--limit` must keep whole (rulings R124, R133, R134): one place for `run`, the CLI and
the result's validator.

A suite whose plan pairs instances seed by seed puts each seed's paired instances next to one
another (`run.plan_instances`), so the first `limit` instances are whole groups only when
`limit` is a multiple of the group's size:

- the turns suite: a conversation and its control (R124), 2;
- the positions suite: the telestich and the acrostic of one seed and target length (R133), 2;
- the lipogram length ladder: one seed's set at every rung (`lipograms.LENGTHS`, R134), 4;
- the chronogram suite: one seed's year at every rung (`chronograms.RUNGS`, R134), 2.

Every other plan has groups of one, and any limit keeps them whole. A limit that would split a
group is refused before anything runs; a saved result whose records split one is refused on
load.
"""

from collections import Counter
from collections.abc import Hashable, Sequence

from denckring_bench.chronograms import RUNGS
from denckring_bench.composition import Composite
from denckring_bench.lipograms import LENGTHS
from denckring_bench.mint import Instance
from denckring_bench.positions import KINDS as POSITION_KINDS
from denckring_bench.positions import target_length
from denckring_bench.templates import Ladder

#: What one group is, per paired plan, for the messages.
_GROUPS: dict[tuple[str, str | None], str] = {
    ("turns", None): "whole conversation-control pairs",
    ("positions", None): "whole telestich-acrostic pairs",
    ("lipograms", "length"): "every rung of a seed, " + ", ".join(map(str, LENGTHS)) + " words",
    ("chronogram", None): "every rung of a seed, " + ", ".join(map(str, RUNGS)) + " words",
}

#: The rulings each paired plan's limit rule comes from.
_RULINGS: dict[tuple[str, str | None], str] = {
    ("turns", None): "R124",
    ("positions", None): "R133",
    ("lipograms", "length"): "R134",
    ("chronogram", None): "R134",
}


def _key(suite: str | None, ladder: Ladder | None) -> tuple[str, str | None]:
    return (suite or "constraints", ladder if suite == "lipograms" else None)


def group_size(suite: str | None, ladder: Ladder | None = None, kinds: int | None = None) -> int:
    """How many adjacent planned instances one group is in `suite` (on `ladder`, for the
    lipogram suite): what a limit must be a multiple of; 1 for a plan with no pairing. A
    positions group is one instance per kind planned: `kinds` of them (all of `KINDS` when not
    given), since a language may exclude a kind (final re-review I3)."""
    match _key(suite, ladder):
        case ("turns", None):
            return 2
        case ("positions", None):
            return max(1, len(POSITION_KINDS) if kinds is None else kinds)
        case ("lipograms", "length"):
            return len(LENGTHS)
        case ("chronogram", None):
            return len(RUNGS)
        case _:
            return 1


def limit_refusal(
    suite: str | None, ladder: Ladder | None, limit: int | None, kinds: int | None = None
) -> str | None:
    """Why `limit` cannot be this plan's, or `None` if it keeps every group whole."""
    size = group_size(suite, ladder, kinds)
    if limit is None or limit % size == 0:
        return None
    key = _key(suite, ladder)
    return (
        f"a {suite} limit keeps {_GROUPS[key]}: a multiple of {size}, not {limit} "
        f"(ruling {_RULINGS[key]})"
    )


def check_limit(
    suite: str | None, ladder: Ladder | None, limit: int | None, kinds: int | None = None
) -> None:
    """`ValueError` if `limit` would split one of the plan's groups."""
    if (why := limit_refusal(suite, ladder, limit, kinds)) is not None:
        raise ValueError(why)


def check_plan(
    tasks: Sequence[Instance | Composite],
    suite: str | None,
    ladder: Ladder | None,
    kinds: int | None = None,
) -> None:
    """`ValueError` if the (limited) plan `tasks` splits a group: run before any model call, so
    a set the result would refuse is never paid for."""
    if split := split_groups(tasks, suite, ladder, kinds):
        size = group_size(suite, ladder, kinds)
        raise ValueError(f"the {suite} plan splits a group of {size}: {split[:3]}")


def group_of(task: Instance | Composite, suite: str | None) -> Hashable:
    """Which group a planned task belongs to: its instance seed, and in the positions suite
    also its target length (one seed has a pair at each length)."""
    if isinstance(task, Composite):
        return task.name
    if suite == "positions":
        return (task.seed, target_length(task))
    return task.seed


def split_groups(
    tasks: Sequence[Instance | Composite],
    suite: str | None,
    ladder: Ladder | None,
    kinds: int | None = None,
) -> list[Hashable]:
    """The groups of `tasks` that are not whole: those with fewer (or more) tasks than one
    group has, in first-seen order. Empty for a plan with no pairing."""
    size = group_size(suite, ladder, kinds)
    if size == 1:
        return []
    counts = Counter(group_of(task, suite) for task in tasks)
    return [group for group, count in counts.items() if count != size]
