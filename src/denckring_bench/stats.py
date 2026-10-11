"""Intervals the suites' headline rates carry (spec D11, shared metric).

- `wilson_interval`: a pass rate's (ruling R92).
- `ratio_interval`: a ratio of sums over answers, `sum(x) / sum(d)`, with the answers as the
  units (a cluster-robust delta-method interval, ruling R87): hits per word and the avoidance
  ratio, whose hits cluster within answers.
- `poisson_interval`: Garwood's exact interval on a count, which assumes every hit independent;
  kept beside the cluster-robust one as the independence-assuming bound.
- `bootstrap_mean_interval`: the headline's, an equal-weight mean of several suites' pass rates
  (a seeded percentile bootstrap, ruling R156).
- `cluster_bootstrap_interval`: a paired difference's, a two-stage bootstrap resampling a
  suite's rows and then the paired units within each drawn row;
  `cluster_bootstrap_mean_interval`: the headline difference's, over every suite at once
  (ruling R179).
- `mcnemar_exact_p`: McNemar's exact test on a comparison's discordant pairs (R179).
"""

import math
import random
from collections.abc import Callable, Mapping, Sequence
from statistics import NormalDist

#: The confidence of every interval the bench reports.
CONFIDENCE = 0.95


def _z(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError(f"a confidence is in (0, 1), not {confidence}")
    return NormalDist().inv_cdf(1 - (1 - confidence) / 2)


def _check_confidence(confidence: float) -> None:
    """Refuse a confidence outside (0, 1) where no z is needed."""
    _z(confidence)


def wilson_interval(
    successes: float, trials: int, confidence: float = CONFIDENCE
) -> tuple[float, float] | None:
    """Wilson's score interval on a binomial proportion; `None` with no trials. `successes` may
    be fractional: with `--samples` K > 1 a per-run rate counts its instances as the trials and
    `p̂ · n` as the successes (R180), which at whole numbers is the integer interval."""
    if not 0 <= successes <= trials:
        raise ValueError(f"successes must be in 0..{trials}, not {successes}")
    if trials == 0:
        return None
    z = _z(confidence)
    p = successes / trials
    scale = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / scale
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / scale
    # At 0 or n successes a bound is exactly 0 or 1; float rounding would leave it a hair off.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == trials else min(1.0, centre + half)
    return low, high


def ratio_interval(
    numerators: Sequence[float], denominators: Sequence[float], confidence: float = CONFIDENCE
) -> tuple[float, float] | None:
    """A delta-method interval on `sum(numerators) / sum(denominators)`, each pair one unit.

    The variance is the ratio estimator's, `n / (n - 1) * sum((x_i - R d_i)^2) / D^2`, so it
    counts how much the units differ rather than assuming every count inside one independent.
    `None` with fewer than two units or a zero denominator. Unclipped: callers clip to their
    range.
    """
    if len(numerators) != len(denominators):
        raise ValueError("one numerator per denominator")
    n = len(numerators)
    total = math.fsum(denominators)
    if n < 2 or total == 0:
        return None
    ratio = math.fsum(numerators) / total
    spread = math.fsum((x - ratio * d) ** 2 for x, d in zip(numerators, denominators, strict=True))
    error = math.sqrt(n / (n - 1) * spread) / total
    z = _z(confidence)
    return ratio - z * error, ratio + z * error


def bootstrap_mean_interval(
    units: Mapping[str, Sequence[float]],
    resamples: int = 10_000,
    seed: int = 0,
    confidence: float = CONFIDENCE,
) -> tuple[float, float] | None:
    """Percentile interval on the equal-weight mean of per-group pass rates, resampling each
    group's units independently with `random.Random(seed)`; `None` if any group is empty (or
    there is no group). A unit is a verdict, or with `--samples` K > 1 the mean of its samples'
    (R180); one group is a bootstrap of one suite's units, each its own cluster.

    Each resample draws every group's units with replacement, in the mapping's order, and takes
    the mean of the groups' pass rates; the bounds are the resampled means at the two tails, so
    the same units, order and seed give the same interval (ruling R156).
    """
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, not {resamples}")
    _check_confidence(confidence)
    groups = [list(group) for group in units.values()]
    if not groups or not all(groups):
        return None
    rng = random.Random(seed)
    means = sorted(
        math.fsum(sum(rng.choices(group, k=len(group))) / len(group) for group in groups)
        / len(groups)
        for _ in range(resamples)
    )
    return _percentile_bounds(means, resamples, confidence)


def _percentile_bounds(
    ordered: Sequence[float], resamples: int, confidence: float
) -> tuple[float, float]:
    """The bootstraps' percentile bounds: the sorted replicates at the two tails (R156)."""
    tail = (1 - confidence) / 2
    return ordered[round(tail * (resamples - 1))], ordered[round((1 - tail) * (resamples - 1))]


#: One paired unit, `(a, b)`: two subjects' verdicts on one instance (R179).
Pair = tuple[float, float]


def _mean_difference(pairs: list[Pair]) -> float:
    return math.fsum(a - b for a, b in pairs) / len(pairs)


def _draw(group: list[list[Pair]], rng: random.Random) -> list[Pair]:
    """One replicate of a group's pairs, in two stages (R179): its rows (clusters) drawn with
    replacement, then each drawn row's pairs with replacement. With one row it is an instance
    bootstrap, so a single-row suite's interval is not the point redrawn every time."""
    return [
        pair
        for cluster in rng.choices(group, k=len(group))
        for pair in rng.choices(cluster, k=len(cluster))
    ]


def _cluster_replicates(
    groups: list[list[list[Pair]]],
    statistic: Callable[[list[list[Pair]]], float],
    resamples: int,
    seed: int,
    confidence: float,
) -> tuple[float, float]:
    """Percentile bounds of `statistic` over `resamples` replicates, each drawing every group in
    order (`_draw`) with one `random.Random(seed)`; every group and cluster is non-empty."""
    rng = random.Random(seed)
    values = sorted(statistic([_draw(group, rng) for group in groups]) for _ in range(resamples))
    return _percentile_bounds(values, resamples, confidence)


def _check_resamples(resamples: int) -> None:
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, not {resamples}")


def cluster_bootstrap_interval(
    clusters: Sequence[Sequence[Pair]],
    *,
    statistic: Callable[[list[Pair]], float] | None = None,
    resamples: int = 10_000,
    seed: int = 0,
    confidence: float = CONFIDENCE,
) -> tuple[float, float] | None:
    """Percentile interval on `statistic` of paired units by a two-stage bootstrap with
    `random.Random(seed)` (ruling R179): each replicate resamples the clusters (rows) with
    replacement, then the paired units within each drawn cluster; `None` when there is no
    pair. The default statistic is the mean of `a - b` over the resampled pairs.

    Empty clusters are dropped; the bounds are taken as in `bootstrap_mean_interval`, so the
    same clusters, order and seed give the same interval.
    """
    _check_resamples(resamples)
    _check_confidence(confidence)
    group = [list(cluster) for cluster in clusters if cluster]
    if not group:
        return None
    single = statistic or _mean_difference
    return _cluster_replicates([group], lambda drawn: single(drawn[0]), resamples, seed, confidence)


def cluster_bootstrap_mean_interval(
    groups: Sequence[Sequence[Sequence[Pair]]],
    *,
    resamples: int = 10_000,
    seed: int = 0,
    confidence: float = CONFIDENCE,
) -> tuple[float, float] | None:
    """Percentile interval on the equal-weight mean of several groups' (suites') mean paired
    differences, each replicate drawing every group in two stages at once (the headline's,
    R179); `None` if there is no group or one has no pair. With one group it is
    `cluster_bootstrap_interval`'s interval."""
    _check_resamples(resamples)
    _check_confidence(confidence)
    kept = [[list(cluster) for cluster in group if cluster] for group in groups]
    if not kept or not all(kept):
        return None
    return _cluster_replicates(
        kept,
        lambda drawn: math.fsum(_mean_difference(pairs) for pairs in drawn) / len(drawn),
        resamples,
        seed,
        confidence,
    )


def _poisson_cdf(k: int, mean: float) -> float:
    """P(X <= k) for X ~ Poisson(mean)."""
    if mean == 0:
        return 1.0
    log_mean = math.log(mean)
    return math.fsum(math.exp(i * log_mean - mean - math.lgamma(i + 1)) for i in range(k + 1))


def _solve(target: Callable[[float], float], low: float, high: float) -> float:
    """The root of a decreasing `target` on [low, high], by bisection."""
    for _ in range(200):
        mid = (low + high) / 2
        if target(mid) > 0:
            low = mid
        else:
            high = mid
        if high - low <= 1e-9 * max(1.0, high):
            break
    return (low + high) / 2


def poisson_interval(count: int, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """The exact (Garwood) two-sided interval on a Poisson mean, given one observed `count`.

    It assumes the events independent: for hits that cluster within answers it is too narrow.
    """
    if count < 0:
        raise ValueError(f"a count is at least 0, not {count}")
    _check_confidence(confidence)
    tail = (1 - confidence) / 2
    high_bound = count + 20 * math.sqrt(count + 1) + 20
    # The upper limit: the mean at which P(X <= count) falls to the tail.
    upper = _solve(lambda m: _poisson_cdf(count, m) - tail, 0.0, high_bound)
    if count == 0:
        return 0.0, upper
    # The lower limit: the mean at which P(X >= count) rises to the tail.
    lower = _solve(lambda m: tail - (1 - _poisson_cdf(count - 1, m)), 0.0, high_bound)
    return lower, upper


def binomial_half_cdf(k: int, n: int) -> float:
    """P(X <= k) for X ~ Binomial(n, 1/2), exactly (`math.comb`); 0 below 0, 1 from n."""
    if n < 0:
        raise ValueError(f"n must be at least 0, got {n}")
    if k < 0:
        return 0.0
    return math.fsum(math.comb(n, i) for i in range(min(k, n) + 1)) / float(2**n)


def mcnemar_exact_p(b: int, c: int) -> float:
    """McNemar's exact two-sided p on the discordant pairs `b` and `c`: min(1, 2 P(X <=
    min(b, c))) for X ~ Binomial(b + c, 1/2); 1 with no discordant pair."""
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts are at least 0, got {b} and {c}")
    if b + c == 0:
        return 1.0
    return min(1.0, 2 * binomial_half_cdf(min(b, c), b + c))
