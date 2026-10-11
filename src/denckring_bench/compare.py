"""Two subjects compared on the instances they share (spec D16, ruling R179).

`compare` pairs two subjects' (`PooledSuite.subject`, `model@level`) units of each suite both
pooled by key (`pooling.unit_key`, R178): a fixture suite's seeds mint one key more than once,
so the k-th occurrence of a key in A pairs with the k-th in B. Units only one subject has are
counted and left out. Per suite it gives the paired difference of strict pass rates (A minus B),
its interval by a cluster bootstrap over rows (`pooling.unit_row`; a conversation's row for
turns) with their paired units (`stats.cluster_bootstrap_interval`), and, where every paired unit
of both is exactly 0 or 1, McNemar's exact p on the discordant pairs. Units are numbers, not
verdicts: with repeat sampling (R180) a unit is a mean of samples, and McNemar no longer applies.

`headline_difference` is the equal-weight mean of the headline set's suites' differences, its
interval from one bootstrap resampling every chosen suite's rows in each replicate
(`stats.cluster_bootstrap_mean_interval`).
"""

from collections import Counter
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field

from denckring_bench.headline import HeadlineSet
from denckring_bench.pooling import PooledSuite
from denckring_bench.stats import (
    Pair,
    cluster_bootstrap_interval,
    cluster_bootstrap_mean_interval,
    mcnemar_exact_p,
)


class SuiteComparison(BaseModel):
    """Two subjects on one suite's shared units (or on the headline's suites)."""

    model_config = ConfigDict(frozen=True)

    label: str
    #: Units both subjects have (paired), and those only one has (left out).
    shared: int
    only_a: int
    only_b: int
    #: Each subject's strict pass rate over the shared units; `None` with none shared.
    a: float | None
    b: float | None
    #: `a - b`, the mean paired difference, and its cluster-bootstrap interval.
    difference: float | None
    low: float | None
    high: float | None
    #: McNemar's exact p, only when every shared unit of both is 0 or 1; never for the headline.
    mcnemar_p: float | None
    #: The discordant pairs: A passes and B fails, and the reverse; with `mcnemar_p`.
    discordant: tuple[int, int] | None
    #: The paired units `(a, b)` by row, in first-seen order: what the bootstrap resamples.
    clusters: tuple[tuple[Pair, ...], ...] = Field(default=(), repr=False)


def _mean(values: Iterable[float]) -> float | None:
    listed = list(values)
    return sum(listed) / len(listed) if listed else None


def _occurrences(keys: list[str]) -> list[tuple[str, int]]:
    """Each key with how many times it came before: a fixture suite's seeds repeat keys."""
    seen: Counter[str] = Counter()
    keyed = []
    for key in keys:
        keyed.append((key, seen[key]))
        seen[key] += 1
    return keyed


def _compare_suite(a: PooledSuite, b: PooledSuite) -> SuiteComparison:
    b_at = {occurrence: j for j, occurrence in enumerate(_occurrences(b.unit_keys))}
    rows: dict[str, list[Pair]] = {}
    for i, occurrence in enumerate(_occurrences(a.unit_keys)):
        j = b_at.get(occurrence)
        if j is not None:
            rows.setdefault(a.unit_rows[i], []).append((float(a.units[i]), float(b.units[j])))
    pairs = [pair for cluster in rows.values() for pair in cluster]
    interval = cluster_bootstrap_interval(list(rows.values()))
    p = discordant = None
    if pairs and all(x in (0.0, 1.0) and y in (0.0, 1.0) for x, y in pairs):
        discordant = (sum(1 for x, y in pairs if x > y), sum(1 for x, y in pairs if x < y))
        p = mcnemar_exact_p(*discordant)
    return SuiteComparison(
        label=a.label,
        shared=len(pairs),
        only_a=len(a.units) - len(pairs),
        only_b=len(b.units) - len(pairs),
        a=_mean(x for x, _ in pairs),
        b=_mean(y for _, y in pairs),
        difference=_mean(x - y for x, y in pairs),
        low=None if interval is None else interval[0],
        high=None if interval is None else interval[1],
        mcnemar_p=p,
        discordant=discordant,
        clusters=tuple(tuple(cluster) for cluster in rows.values()),
    )


def compare(a: str, b: str, pooled: list[PooledSuite]) -> list[SuiteComparison]:
    """Subjects `a` and `b` (`model@level`, or a model with no level) on each label both have
    in `pooled`, sorted by label (R179)."""
    own_a = {suite.label: suite for suite in pooled if suite.subject == a}
    own_b = {suite.label: suite for suite in pooled if suite.subject == b}
    return [_compare_suite(own_a[label], own_b[label]) for label in sorted(own_a.keys() & own_b)]


def headline_difference(
    comparisons: list[SuiteComparison], chosen: HeadlineSet
) -> SuiteComparison | None:
    """The equal-weight mean of `chosen`'s suites' differences (`headline v<version>`), its
    interval from one bootstrap over every chosen suite's rows (R179); `None` unless every
    chosen suite is compared with shared units. Its counts are the suites' sums; McNemar is not
    given."""
    by_label = {c.label: c for c in comparisons}
    picked = [by_label.get(label) for label in chosen.suites]
    if not picked or any(c is None or not c.shared for c in picked):
        return None
    suites = [c for c in picked if c is not None]
    interval = cluster_bootstrap_mean_interval([c.clusters for c in suites])
    assert interval is not None  # every suite has a pair
    return SuiteComparison(
        label=f"headline v{chosen.version}",
        shared=sum(c.shared for c in suites),
        only_a=sum(c.only_a for c in suites),
        only_b=sum(c.only_b for c in suites),
        a=_mean(c.a for c in suites if c.a is not None),
        b=_mean(c.b for c in suites if c.b is not None),
        difference=_mean(c.difference for c in suites if c.difference is not None),
        low=interval[0],
        high=interval[1],
        mcnemar_p=None,
        discordant=None,
        clusters=tuple(cluster for c in suites for cluster in c.clusters),
    )
