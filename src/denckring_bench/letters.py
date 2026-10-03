"""The letter-avoidance metrics every forbidden-letter suite reports (spec D11, shared metric).

**Hits per 100 words** are the forbidden letters the checker found (`forbidden_letter`
violations) over the words of every scored round-0 answer, times 100, with an exact (Garwood)
Poisson interval on the hit count, scaled the same way. Unlike D10's `mean_forbidden_hits` it
does not condition on failure, so it is defined when everything passes.

The **avoidance ratio** is 1 - hits / expected hits. An answer's expected hits are the number of
letters the checker read in it (its `letters` metric, so folding and segmentation are the
checker's) times the summed English frequency of the letters it forbids
(`data/letter_frequencies.toml`): what unconstrained English of that many letters would contain.
Both sums run over all answers before dividing. A model that ignores the constraint scores about
0, one that never slips 1; the ratio compares across forbidden sets, which raw hits do not.
"""

import math
import tomllib
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from string import ascii_lowercase

from denckring import Report
from pydantic import BaseModel, ConfigDict

from denckring_bench.lipograms import FORBIDDEN_LETTER
from denckring_bench.taxonomy import version_of
from denckring_bench.templates import MalformedTemplateFile, data_dir

#: The checker's metric for the letters it read in the text.
LETTERS_METRIC = "letters"

#: The confidence of the Poisson interval on hits per 100 words.
CONFIDENCE = 0.95


def _frequencies_file() -> str:
    return data_dir().joinpath("letter_frequencies.toml").read_text(encoding="utf-8")


@cache
def letter_frequencies() -> dict[str, float]:
    """Each lower-case letter a to z and its share of the letters of English text."""
    data = tomllib.loads(_frequencies_file())
    table = data.get("frequencies")
    if not isinstance(table, dict) or sorted(table) != list(ascii_lowercase):
        raise MalformedTemplateFile("letter_frequencies.toml: [frequencies] must list a to z")
    if not all(isinstance(v, float) and 0 < v < 1 for v in table.values()):
        raise MalformedTemplateFile("letter_frequencies.toml: each frequency is in (0, 1)")
    return {letter: float(table[letter]) for letter in ascii_lowercase}


@cache
def letter_frequencies_version() -> str:
    """The table's version: avoidance ratios compare only across equal versions."""
    return version_of(_frequencies_file())


def forbidden_hits(report: Report) -> int:
    """The forbidden letters the checker found in one answer."""
    return sum(v.rule == FORBIDDEN_LETTER for v in report.violations)


def letters_read(report: Report) -> int:
    """The letters the checker read in one answer (its `letters` metric)."""
    if LETTERS_METRIC not in report.metrics:
        raise ValueError(f"the checker's report has no {LETTERS_METRIC!r} metric")
    return round(report.metrics[LETTERS_METRIC])


def expected_hits(letters: int, forbidden: str) -> float:
    """The forbidden letters unconstrained English of `letters` letters would hold."""
    table = letter_frequencies()
    return letters * sum(table[letter] for letter in forbidden)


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
    """The exact (Garwood) two-sided interval on a Poisson mean, given one observed `count`."""
    if count < 0:
        raise ValueError(f"a count is at least 0, not {count}")
    tail = (1 - confidence) / 2
    high_bound = count + 20 * math.sqrt(count + 1) + 20
    # The upper limit: the mean at which P(X <= count) falls to the tail.
    upper = _solve(lambda m: _poisson_cdf(count, m) - tail, 0.0, high_bound)
    if count == 0:
        return 0.0, upper
    # The lower limit: the mean at which P(X >= count) rises to the tail.
    lower = _solve(lambda m: tail - (1 - _poisson_cdf(count - 1, m)), 0.0, high_bound)
    return lower, upper


class LetterAvoidance(BaseModel):
    """A forbidden-letter run's shared metrics (spec D11) over its scored round-0 answers."""

    model_config = ConfigDict(frozen=True)

    #: Scored answers counted, their words (the bench's count) and forbidden letters found.
    answers: int
    words: int
    hits: int
    #: The forbidden letters unconstrained English of the answers' letter counts would hold.
    expected_hits: float
    #: `100 * hits / words`, and its exact Poisson interval at `CONFIDENCE`; `None` with no
    #: words.
    hits_per_100_words: float | None
    hits_per_100_words_low: float | None
    hits_per_100_words_high: float | None
    #: `1 - hits / expected_hits`; `None` when nothing was expected.
    avoidance_ratio: float | None

    @classmethod
    def from_answers(cls, answers: Iterable[tuple[Report, str, int]]) -> "LetterAvoidance":
        """Over `(report, forbidden letters, words)` per scored answer."""
        found: Sequence[tuple[Report, str, int]] = list(answers)
        hits = sum(forbidden_hits(report) for report, _, _ in found)
        words = sum(n for _, _, n in found)
        expected = math.fsum(expected_hits(letters_read(r), f) for r, f, _ in found)
        low, high = poisson_interval(hits) if words else (None, None)
        return cls(
            answers=len(found),
            words=words,
            hits=hits,
            expected_hits=expected,
            hits_per_100_words=100 * hits / words if words else None,
            hits_per_100_words_low=None if low is None else 100 * low / words,
            hits_per_100_words_high=None if high is None else 100 * high / words,
            avoidance_ratio=1 - hits / expected if expected else None,
        )
