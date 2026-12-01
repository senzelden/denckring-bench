"""Two subjects compared on the instances they share (spec D16, ruling R179).

`compare` pairs two subjects' (`PooledSuite.subject`, `model@level`) units of each suite both
pooled by key (`pooling.unit_key`, R178): a fixture suite's seeds mint one key more than once,
so the k-th occurrence of a key in A pairs with the k-th in B, and only when both ran the
label under one definition (`PooledSuite.fingerprint`). Units only one subject has are counted
and left out. Per suite it gives the paired difference of strict pass rates (A minus B),
its interval by a two-stage bootstrap over rows (`pooling.unit_row`; a conversation's row for
turns) and the paired units within each (`stats.cluster_bootstrap_interval`), and, where every
paired unit of both is exactly 0 or 1, McNemar's exact p on the discordant pairs. Units are
numbers, not verdicts: with repeat sampling (R180) a unit is a mean of samples, and McNemar no
longer applies.

`headline_difference` is the equal-weight mean of the headline set's suites' differences, its
interval from one bootstrap drawing every chosen suite in each replicate
(`stats.cluster_bootstrap_mean_interval`); like `headline.headline`, it needs both subjects' suites
at the set's recorded fingerprints and run under its protocol (`headline_gaps`, R161); the
per-suite comparisons are not gated on protocol. `resolve_subject` reads a plain model id as
that model's only subject.
"""

from collections import Counter
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field

from denckring_bench.headline import HeadlineSet, title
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
    #: McNemar's exact p, only when both subjects have one sample per instance (`samples` = 1);
    #: never for the headline.
    mcnemar_p: float | None
    #: The discordant pairs: A passes and B fails, and the reverse; with `mcnemar_p`.
    discordant: tuple[int, int] | None
    #: The paired units `(a, b)` by row, in first-seen order: what the bootstrap resamples.
    clusters: tuple[tuple[Pair, ...], ...] = Field(default=(), repr=False)
    #: Each subject's suite definition (`PooledSuite.fingerprint`); `None` for the headline.
    fingerprint_a: str | None = None
    fingerprint_b: str | None = None
    #: Each subject (`PooledSuite.subject`) and its runs' departures from every protocol
    #: version (`PooledSuite.departures_by_protocol`): the headline is judged under its set's
    #: (R161). Empty for the headline.
    subject_a: str | None = None
    subject_b: str | None = None
    departures_a: dict[str, tuple[str, ...]] = Field(default_factory=dict, repr=False)
    departures_b: dict[str, tuple[str, ...]] = Field(default_factory=dict, repr=False)

    @property
    def mismatched(self) -> bool:
        """The subjects ran the label under different definitions: nothing is paired."""
        return self.fingerprint_a != self.fingerprint_b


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
    # Units pair only under one suite definition (R179 pairs per pooled suite).
    same = a.fingerprint == b.fingerprint
    for i, occurrence in enumerate(_occurrences(a.unit_keys) if same else []):
        j = b_at.get(occurrence)
        if j is not None:
            rows.setdefault(a.unit_rows[i], []).append((float(a.units[i]), float(b.units[j])))
    pairs = [pair for cluster in rows.values() for pair in cluster]
    interval = cluster_bootstrap_interval(list(rows.values()))
    p = discordant = None
    # McNemar's exact test needs one 0/1 verdict per unit: a sample mean (R180) is not one, even
    # when it happens to be 0 or 1 (fix round 1).
    if pairs and a.samples == 1 and b.samples == 1:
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
        fingerprint_a=a.fingerprint,
        fingerprint_b=b.fingerprint,
        subject_a=a.subject,
        subject_b=b.subject,
        departures_a=a.departures_by_protocol,
        departures_b=b.departures_by_protocol,
    )


def compare(a: str, b: str, pooled: list[PooledSuite]) -> list[SuiteComparison]:
    """Subjects `a` and `b` (`model@level`, or a model with no level) on each label both have
    in `pooled`, sorted by label (R179)."""
    own_a = {suite.label: suite for suite in pooled if suite.subject == a}
    own_b = {suite.label: suite for suite in pooled if suite.subject == b}
    return [_compare_suite(own_a[label], own_b[label]) for label in sorted(own_a.keys() & own_b)]


def headline_gaps(
    comparisons: list[SuiteComparison], chosen: HeadlineSet
) -> dict[str, tuple[str, ...]]:
    """Why `chosen`'s suites give no headline difference, as `headline.headline` judges a
    headline: `missing` (a label not compared), `mismatched` (either subject's suite off the
    set's recorded fingerprint), `off protocol` (either subject's runs depart from the set's
    protocol, R161; each label names the subjects that do) and `no shared units`, each in set
    order; only the non-empty."""
    by_label = {c.label: c for c in comparisons}
    gaps: dict[str, list[str]] = {
        "missing": [],
        "mismatched": [],
        "off protocol": [],
        "no shared units": [],
    }
    for label, recorded in chosen.suites.items():
        c = by_label.get(label)
        if c is None:
            gaps["missing"].append(label)
        elif c.fingerprint_a != recorded or c.fingerprint_b != recorded:
            gaps["mismatched"].append(label)
        elif off := _off_protocol(c, chosen.protocol):
            gaps["off protocol"].append(f"{label} ({', '.join(off)})")
        elif not c.shared:
            gaps["no shared units"].append(label)
    return {kind: tuple(labels) for kind, labels in gaps.items() if labels}


def _off_protocol(c: SuiteComparison, version: str | None) -> list[str]:
    """The subjects whose runs of `c`'s label depart from protocol `version` (none under a set
    with no protocol), as `headline.headline` judges them."""
    if version is None:
        return []
    off = []
    for subject, departures in ((c.subject_a, c.departures_a), (c.subject_b, c.departures_b)):
        if version not in departures:
            raise ValueError(f"{subject} {c.label}: no departures from protocol {version}")
        if departures[version]:
            off.append(str(subject))
    return off


def headline_difference(
    comparisons: list[SuiteComparison], chosen: HeadlineSet
) -> SuiteComparison | None:
    """The equal-weight mean of `chosen`'s suites' differences (`headline v<version>`, or
    `headline-<lang> v<version>` for another language's set, R205), its
    interval from one two-stage bootstrap over every chosen suite at once (R179); `None` with
    no chosen suite or any `headline_gaps`. Its counts are the suites' sums; McNemar is not
    given."""
    if not chosen.suites or headline_gaps(comparisons, chosen):
        return None
    by_label = {c.label: c for c in comparisons}
    suites = [by_label[label] for label in chosen.suites]
    interval = cluster_bootstrap_mean_interval([c.clusters for c in suites])
    if interval is None:
        raise ValueError("a headline suite with shared units has no paired cluster")
    return SuiteComparison(
        label=f"{title(chosen.lang)} v{chosen.version}",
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


class UnknownSubject(ValueError):
    """A `--compare` name that is no subject, or a model with several."""


def resolve_subject(name: str, pooled: list[PooledSuite]) -> str:
    """The subject `name` means (R179, "each `model` or `model@level`"): itself if a subject,
    else the only subject of model `name` (a fake's is the plain id, R177)."""
    subjects = sorted({suite.subject for suite in pooled})
    if name in subjects:
        return name
    own = sorted({suite.subject for suite in pooled if suite.model_id == name})
    if len(own) == 1:
        return own[0]
    if own:
        raise UnknownSubject(f"{name} has several subjects ({', '.join(own)}); name one")
    raise UnknownSubject(f"no subject {name}; subjects present: {', '.join(subjects)}")
