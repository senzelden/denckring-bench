"""The intervals (spec D11): Wilson on a pass rate, Garwood on a count, and the answer-level
delta-method interval on a ratio of sums. Each test checks the defining equation directly, so it
does not rest on a table."""

import math

import pytest

from denckring_bench.stats import (
    CONFIDENCE,
    binomial_half_cdf,
    cluster_bootstrap_interval,
    cluster_bootstrap_mean_interval,
    mcnemar_exact_p,
    poisson_interval,
    ratio_interval,
    wilson_interval,
)

Z = 1.959963984540054  # the standard normal's 97.5th percentile
TAIL = (1 - CONFIDENCE) / 2


def _cdf(k: int, mean: float) -> float:
    """P(X <= k), X ~ Poisson(mean), by the pmf's recurrence: independent of `stats`."""
    term = total = math.exp(-mean)
    for i in range(1, k + 1):
        term *= mean / i
        total += term
    return total


# --- Garwood -------------------------------------------------------------------------------------


@pytest.mark.parametrize("count", [0, 1, 3, 10, 100, 500])
def test_each_poisson_tail_is_half_the_miss_rate(count: int) -> None:
    """The upper limit leaves P(X <= count) = alpha/2, the lower P(X >= count) = alpha/2."""
    low, high = poisson_interval(count)
    assert _cdf(count, high) == pytest.approx(TAIL, rel=1e-6)
    if count == 0:
        assert low == 0
    else:
        assert 1 - _cdf(count - 1, low) == pytest.approx(TAIL, rel=1e-6)


@pytest.mark.parametrize(
    ("count", "low", "high"),
    # Garwood's exact 95% limits as tabulated (0: 3.689; 10: 4.795-18.390).
    [(0, 0.0, 3.689), (1, 0.0253, 5.572), (10, 4.795, 18.390), (100, 81.36, 121.63)],
)
def test_the_poisson_limits_match_the_table(count: int, low: float, high: float) -> None:
    assert poisson_interval(count) == pytest.approx((low, high), abs=2e-3, rel=1e-4)


def test_the_poisson_interval_holds_the_count_and_widens_with_confidence() -> None:
    for count in (1, 7, 119, 4000):
        low, high = poisson_interval(count)
        assert low < count < high
        wider = poisson_interval(count, confidence=0.99)
        assert wider[0] < low and wider[1] > high
    with pytest.raises(ValueError):
        poisson_interval(-1)


# --- Wilson --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("successes", "trials"), [(0, 10), (5, 10), (10, 10), (6, 40), (1, 3)])
def test_the_wilson_bounds_solve_the_score_equation(successes: int, trials: int) -> None:
    """Each bound p solves (p_hat - p)^2 = z^2 p (1 - p) / n, the score test at alpha."""
    found = wilson_interval(successes, trials)
    assert found is not None
    p_hat = successes / trials
    for p in found:
        assert (p_hat - p) ** 2 == pytest.approx(Z * Z * p * (1 - p) / trials, abs=1e-12)
    low, high = found
    assert 0 <= low <= p_hat <= high <= 1 and low < high


def test_wilson_has_no_interval_without_trials() -> None:
    assert wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        wilson_interval(4, 3)


# --- the ratio of sums ---------------------------------------------------------------------------


def test_the_ratio_interval_is_the_delta_method_by_unit() -> None:
    hits, words = [0.0, 6.0, 1.0], [200.0, 100.0, 150.0]
    ratio = sum(hits) / sum(words)
    spread = sum((x - ratio * d) ** 2 for x, d in zip(hits, words, strict=True))
    error = math.sqrt(3 / 2 * spread) / sum(words)
    found = ratio_interval(hits, words)
    assert found == pytest.approx((ratio - Z * error, ratio + Z * error))


def test_the_ratio_interval_measures_how_the_answers_differ() -> None:
    """Equal answers give a zero-width interval; the same hits piled into one answer give one
    wider than Garwood's, which assumes them independent."""
    even = ratio_interval([3.0] * 20, [150.0] * 20)
    assert even is not None and even[1] - even[0] == pytest.approx(0, abs=1e-12)
    piled = ratio_interval([60.0] + [0.0] * 19, [150.0] * 20)
    assert piled is not None
    garwood = poisson_interval(60)
    assert piled[1] - piled[0] > (garwood[1] - garwood[0]) / 3000


def test_the_ratio_interval_needs_two_units_and_a_denominator() -> None:
    assert ratio_interval([1.0], [100.0]) is None
    assert ratio_interval([0.0, 0.0], [0.0, 0.0]) is None
    with pytest.raises(ValueError):
        ratio_interval([1.0], [1.0, 2.0])


@pytest.mark.parametrize("n", [0, 1, 5, 12])
def test_the_binomial_half_cdf_sums_the_pmf(n: int) -> None:
    """Against the pmf summed by hand from Pascal's triangle, independent of `math.comb`."""
    row = [1]
    for _ in range(n):
        row = [a + b for a, b in zip([0, *row], [*row, 0], strict=True)]
    for k in range(-1, n + 2):
        expected = sum(row[: max(0, min(k, n) + 1)]) / 2**n
        assert binomial_half_cdf(k, n) == pytest.approx(expected, abs=1e-15)
    with pytest.raises(ValueError):
        binomial_half_cdf(0, -1)


@pytest.mark.parametrize(
    ("b", "c", "p"),
    [(0, 0, 1.0), (0, 5, 2 / 32), (1, 9, 2 * 11 / 1024), (3, 3, 1.0), (4, 0, 0.125)],
)
def test_mcnemars_exact_p_is_twice_the_smaller_tail_capped_at_one(b: int, c: int, p: float) -> None:
    assert mcnemar_exact_p(b, c) == pytest.approx(p)
    assert mcnemar_exact_p(c, b) == mcnemar_exact_p(b, c), "symmetric in b and c"


def test_mcnemar_refuses_a_negative_count() -> None:
    with pytest.raises(ValueError):
        mcnemar_exact_p(-1, 2)


# --- the cluster bootstrap (R179) -----------------------------------------------------------

#: Paired units `(a, b)` in three row clusters.
CLUSTERS = [
    [(1.0, 0.0), (1.0, 1.0), (0.0, 0.0)],
    [(1.0, 0.0), (1.0, 0.0)],
    [(0.0, 1.0), (1.0, 1.0), (0.0, 0.0), (1.0, 0.0)],
]


def test_the_cluster_bootstrap_is_reproducible_and_holds_the_estimate() -> None:
    pairs = [pair for cluster in CLUSTERS for pair in cluster]
    estimate = sum(a - b for a, b in pairs) / len(pairs)
    first = cluster_bootstrap_interval(CLUSTERS)
    assert first == cluster_bootstrap_interval(CLUSTERS)
    assert first is not None and first[0] <= estimate <= first[1]
    assert first[0] < first[1]


def test_one_row_with_mixed_differences_has_a_nonzero_interval() -> None:
    # Two stages (R179): a single-row suite still resamples its pairs, so the interval is an
    # instance bootstrap's, not the point redrawn every time.
    interval = cluster_bootstrap_interval([CLUSTERS[2]])
    assert interval is not None and interval[0] < 0.0 < interval[1]
    assert interval == cluster_bootstrap_interval([CLUSTERS[2]])
    # Pairs that all differ alike give the point itself.
    assert cluster_bootstrap_interval([CLUSTERS[1]]) == (1.0, 1.0)


def test_the_cluster_bootstrap_takes_a_statistic() -> None:
    def a_rate(pairs: list[tuple[float, float]]) -> float:
        return sum(a for a, _ in pairs) / len(pairs)

    low, high = cluster_bootstrap_interval([CLUSTERS[1]], statistic=a_rate) or (None, None)
    assert low == high == 1.0


def test_the_cluster_bootstrap_has_no_interval_without_a_pair() -> None:
    assert cluster_bootstrap_interval([]) is None
    assert cluster_bootstrap_interval([[], []]) is None


def test_the_cluster_bootstrap_refuses_a_bad_confidence_or_resample_count() -> None:
    with pytest.raises(ValueError, match="confidence"):
        cluster_bootstrap_interval(CLUSTERS, confidence=1.0)
    with pytest.raises(ValueError, match="resamples"):
        cluster_bootstrap_interval(CLUSTERS, resamples=0)


def test_the_mean_of_one_groups_differences_is_that_groups_interval() -> None:
    assert cluster_bootstrap_mean_interval([CLUSTERS]) == cluster_bootstrap_interval(CLUSTERS)


def test_the_mean_interval_averages_the_groups_and_needs_each() -> None:
    both = cluster_bootstrap_mean_interval([[CLUSTERS[1]], [[(0.0, 0.0), (1.0, 1.0)]]])
    assert both == (0.5, 0.5)
    assert cluster_bootstrap_mean_interval([[CLUSTERS[1]], []]) is None
    assert cluster_bootstrap_mean_interval([]) is None
