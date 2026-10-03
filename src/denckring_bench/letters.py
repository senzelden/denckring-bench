"""The letter-avoidance metrics every forbidden-letter suite reports (spec D11, shared metric).

**Hits per 100 words** are the forbidden letters the checker found (`forbidden_letter`
violations) over the words of every scored round-0 answer, times 100. Its interval takes the
answers as units (`stats.ratio_interval`, ruling R87), since hits cluster within answers; Garwood's
exact Poisson interval, which assumes them independent, is kept beside it. Unlike D10's
`mean_forbidden_hits` it does not condition on failure, so it is defined when everything passes.

The **avoidance ratio** is 1 - hits / expected hits. An answer's expected hits are the number of
letters the checker read in it (its `letters` metric, so folding and segmentation are the
checker's) times the summed English frequency of the letters it forbids
(`data/letter_frequencies.toml`): what unconstrained English of that many letters would contain.
Both sums run over all answers before dividing, and the ratio has the same answer-level interval.
The baseline is generic English by design (ruling R88), not the model's own unconstrained prose:
one fixed scale for every model and set, on which a model that ignores the constraint scores
about 0 and one that never slips 1; it compares across forbidden sets, which raw hits do not.
"""

import json
import math
import tomllib
from collections.abc import Iterable, Sequence
from functools import cache
from string import ascii_lowercase

from denckring import Report
from pydantic import BaseModel, ConfigDict

from denckring_bench.lipograms import FORBIDDEN_LETTER
from denckring_bench.stats import poisson_interval, ratio_interval
from denckring_bench.taxonomy import version_of
from denckring_bench.templates import MalformedTemplateFile, data_dir

#: The checker's metric for the letters it read in the text.
LETTERS_METRIC = "letters"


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


def table_version(text: str) -> str:
    """A table file's version: its parsed content as canonical JSON, hashed, so a comment or a
    reordering does not move it (ruling R90)."""
    return version_of(json.dumps(tomllib.loads(text), sort_keys=True, separators=(",", ":")))


@cache
def letter_frequencies_version() -> str:
    """The table's version: avoidance ratios compare only across equal versions."""
    return table_version(_frequencies_file())


def forbidden_hits(report: Report) -> int:
    """The forbidden letters the checker found in one answer."""
    return sum(v.rule == FORBIDDEN_LETTER for v in report.violations)


def letters_read(report: Report) -> int:
    """The letters the checker read in one answer (its `letters` metric): a count, so a value
    that is not a whole number is refused rather than rounded (ruling R91)."""
    if LETTERS_METRIC not in report.metrics:
        raise ValueError(f"the checker's report has no {LETTERS_METRIC!r} metric")
    value = report.metrics[LETTERS_METRIC]
    if not float(value).is_integer() or value < 0:
        raise ValueError(f"the checker's {LETTERS_METRIC!r} metric is no count: {value!r}")
    return int(value)


def expected_hits(letters: int, forbidden: str) -> float:
    """The forbidden letters unconstrained English of `letters` letters would hold."""
    table = letter_frequencies()
    return letters * sum(table[letter] for letter in forbidden)


class LetterAvoidance(BaseModel):
    """A forbidden-letter run's shared metrics (spec D11) over its scored round-0 answers."""

    model_config = ConfigDict(frozen=True)

    #: Scored answers counted, their words (the bench's count) and forbidden letters found.
    answers: int
    words: int
    hits: int
    #: The forbidden letters unconstrained English of the answers' letter counts would hold.
    expected_hits: float
    #: `100 * hits / words`; `None` with no words.
    hits_per_100_words: float | None
    #: Its cluster-robust interval at `stats.CONFIDENCE`, the answers as units
    #: (`stats.ratio_interval`, ruling R87), the low end clipped at 0; `None` with fewer than two
    #: answers.
    hits_per_100_words_low: float | None
    hits_per_100_words_high: float | None
    #: Garwood's exact interval, which assumes every hit independent (too narrow when hits
    #: cluster within answers, as they do); `None` with no words.
    hits_per_100_words_poisson_low: float | None
    hits_per_100_words_poisson_high: float | None
    #: `1 - hits / expected_hits`; `None` when nothing was expected.
    avoidance_ratio: float | None
    #: Its cluster-robust interval (ruling R88), the high end clipped at 1; `None` as the hits'.
    avoidance_ratio_low: float | None
    avoidance_ratio_high: float | None

    @classmethod
    def from_answers(cls, answers: Iterable[tuple[Report, str, int]]) -> "LetterAvoidance":
        """Over `(report, forbidden letters, words)` per scored answer."""
        found: Sequence[tuple[Report, str, int]] = list(answers)
        hits = [forbidden_hits(report) for report, _, _ in found]
        words = [n for _, _, n in found]
        expected = [expected_hits(letters_read(r), f) for r, f, _ in found]
        total_hits, total_words, total_expected = sum(hits), sum(words), math.fsum(expected)
        poisson = poisson_interval(total_hits) if total_words else None
        rate = ratio_interval(hits, words)
        share = ratio_interval(hits, expected)
        return cls(
            answers=len(found),
            words=total_words,
            hits=total_hits,
            expected_hits=total_expected,
            hits_per_100_words=100 * total_hits / total_words if total_words else None,
            hits_per_100_words_low=None if rate is None else max(0.0, 100 * rate[0]),
            hits_per_100_words_high=None if rate is None else 100 * rate[1],
            hits_per_100_words_poisson_low=None
            if poisson is None
            else 100 * poisson[0] / total_words,
            hits_per_100_words_poisson_high=(
                None if poisson is None else 100 * poisson[1] / total_words
            ),
            avoidance_ratio=1 - total_hits / total_expected if total_expected else None,
            avoidance_ratio_low=None if share is None else 1 - share[1],
            avoidance_ratio_high=None if share is None else min(1.0, 1 - share[0]),
        )
