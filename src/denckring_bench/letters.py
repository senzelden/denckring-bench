"""The letter-avoidance metrics every forbidden-letter suite reports (spec D11, shared metric).

**Hits per 100 words** are the forbidden letters the checker found (`forbidden_letter`
violations) over the words of every scored round-0 answer, times 100. Its interval is the wider of
two (ruling R99): the one that takes the answers as units (`stats.ratio_interval`, ruling R87),
since hits cluster within answers, and Garwood's exact Poisson interval on the pooled hits, which
assumes them independent but does not collapse to zero width when no answer has a hit (its upper
end at 0 hits is 3.689 / words). Under two answers it is Garwood's alone. Garwood's is also kept
on its own. Unlike D10's
`mean_forbidden_hits` it does not condition on failure, so it is defined when everything passes.

The **avoidance ratio** is 1 - hits / expected hits. An answer's expected hits are the number of
letters the checker read in it (its `letters` metric, so folding and segmentation are the
checker's) times the summed English frequency of the letters it forbids
(`data/letter_frequencies.toml`): what unconstrained English of that many letters would contain.
Both sums run over all answers before dividing, and the ratio's interval is built the same way.
The baseline is generic English by design (ruling R88), not the model's own unconstrained prose:
one fixed scale for every model and set, on which a model that ignores the constraint scores
about 0 and one that never slips 1; it compares across forbidden sets, which raw hits do not.

The **slip rate** λ (spec D11 §1, the length ladder's summary) is the maximum-likelihood
per-word rate of a Poisson slip model with each answer's words as its exposure: pooled hits over
pooled words, the same ratio as hits per 100 words, with the same interval. W50 =
ln 2 / λ is the length at which that model's pass@1, e^(-λW), would be one half; its interval is
λ's mapped through ln 2 / λ (ruling R97).
"""

import json
import math
import tomllib
from collections.abc import Hashable, Iterable, Sequence
from functools import cache
from string import ascii_lowercase

from denckring import Lang, Report
from pydantic import BaseModel, ConfigDict

from denckring_bench.lipograms import FORBIDDEN_LETTER
from denckring_bench.stats import poisson_interval, ratio_interval
from denckring_bench.taxonomy import version_of
from denckring_bench.templates import MalformedTemplateFile, data_dir

#: The checker's metric for the letters it read in the text.
LETTERS_METRIC = "letters"


#: Each language's letter table, a file in `data/`: English's is the one it always was, so its
#: version is unchanged (R188); German's is its own, with its own version (R191).
FREQUENCY_FILES: dict[Lang, str] = {
    "en": "letter_frequencies.toml",
    "de": "letter_frequencies.de.toml",
}


def _frequency_file_name(lang: Lang) -> str:
    if (name := FREQUENCY_FILES.get(lang)) is None:
        raise ValueError(f"no letter frequency table for {lang!r}")
    return name


def _frequencies_file(lang: Lang = "en") -> str:
    return data_dir().joinpath(_frequency_file_name(lang)).read_text(encoding="utf-8")


@cache
def letter_frequencies(lang: Lang = "en") -> dict[str, float]:
    """Each lower-case letter a to z and its share of the letters of text in `lang`."""
    name = _frequency_file_name(lang)
    data = tomllib.loads(_frequencies_file(lang))
    table = data.get("frequencies")
    if not isinstance(table, dict) or sorted(table) != list(ascii_lowercase):
        raise MalformedTemplateFile(f"{name}: [frequencies] must list a to z")
    if not all(isinstance(v, float) and 0 < v < 1 for v in table.values()):
        raise MalformedTemplateFile(f"{name}: each frequency is in (0, 1)")
    if data.get("lang") != lang:
        raise MalformedTemplateFile(f"{name}: its lang is not {lang!r}")
    return {letter: float(table[letter]) for letter in ascii_lowercase}


def table_version(text: str) -> str:
    """A table file's version: its parsed content as canonical JSON, hashed, so a comment or a
    reordering does not move it (ruling R90)."""
    return version_of(json.dumps(tomllib.loads(text), sort_keys=True, separators=(",", ":")))


@cache
def letter_frequencies_version(lang: Lang = "en") -> str:
    """`lang`'s table's version: avoidance ratios compare only across equal versions."""
    return table_version(_frequencies_file(lang))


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


def expected_hits(letters: int, forbidden: str, lang: Lang = "en") -> float:
    """The forbidden letters unconstrained text in `lang` of `letters` letters would hold."""
    table = letter_frequencies(lang)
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
    #: Its interval at `stats.CONFIDENCE`: the wider of the cluster-robust one, the answers as
    #: units (`stats.ratio_interval`, ruling R87), and Garwood's below (ruling R99), Garwood's
    #: alone under two answers; the low end clipped at 0. `None` with no words.
    hits_per_100_words_low: float | None
    hits_per_100_words_high: float | None
    #: Garwood's exact interval, which assumes every hit independent (too narrow when hits
    #: cluster within answers, as they do); `None` with no words.
    hits_per_100_words_poisson_low: float | None
    hits_per_100_words_poisson_high: float | None
    #: `1 - hits / expected_hits`; `None` when nothing was expected.
    avoidance_ratio: float | None
    #: Its interval, built as the hits' (rulings R88, R99), the high end clipped at 1; `None`
    #: when nothing was expected.
    avoidance_ratio_low: float | None
    avoidance_ratio_high: float | None

    @classmethod
    def from_answers(
        cls,
        answers: Iterable[tuple[Report, str, int]],
        clusters: Sequence[Hashable] | None = None,
        lang: Lang = "en",
    ) -> "LetterAvoidance":
        """Over `(report, forbidden letters, words)` per scored answer in `lang`, whose letter
        table gives the expected hits. With `clusters`, one
        per answer (its instance, in a run with `--samples` K > 1), the cluster-robust intervals
        take each cluster's summed hits, words and expected hits as one unit (R180); Garwood's
        bound and the point values are over every answer either way."""
        found: Sequence[tuple[Report, str, int]] = list(answers)
        hits = [forbidden_hits(report) for report, _, _ in found]
        words = [n for _, _, n in found]
        expected = [expected_hits(letters_read(r), f, lang) for r, f, _ in found]
        total_hits, total_words, total_expected = sum(hits), sum(words), math.fsum(expected)
        poisson = poisson_interval(total_hits) if total_words else None
        units_hits: Sequence[float] = hits
        units_words: Sequence[float] = words
        units_expected: Sequence[float] = expected
        if clusters is not None:
            if len(clusters) != len(found):
                raise ValueError("one cluster per answer")
            summed: dict[Hashable, list[float]] = {}
            for key, h, w, e in zip(clusters, hits, words, expected, strict=True):
                unit = summed.setdefault(key, [0.0, 0.0, 0.0])
                unit[0], unit[1], unit[2] = unit[0] + h, unit[1] + w, unit[2] + e
            units_hits = [u[0] for u in summed.values()]
            units_words = [u[1] for u in summed.values()]
            units_expected = [u[2] for u in summed.values()]
        rate = _wider(ratio_interval(units_hits, units_words), _scaled(poisson, total_words))
        share = _wider(ratio_interval(units_hits, units_expected), _scaled(poisson, total_expected))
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


def _scaled(interval: tuple[float, float] | None, by: float) -> tuple[float, float] | None:
    """A count's interval as a rate per unit of `by`; `None` without one or with `by` 0."""
    return None if interval is None or not by else (interval[0] / by, interval[1] / by)


def _wider(
    one: tuple[float, float] | None, other: tuple[float, float] | None
) -> tuple[float, float] | None:
    """The interval spanning both (ruling R99); either alone when the other is `None`."""
    if one is None or other is None:
        return one or other
    return min(one[0], other[0]), max(one[1], other[1])


def _half_length(rate: float | None) -> float | None:
    """ln 2 / `rate`: `None` (unbounded) at a rate of 0 or less, or with no rate."""
    return None if rate is None or rate <= 0 else math.log(2) / rate


class SlipRate(BaseModel):
    """The fitted per-word slip rate λ and W50 (spec D11 §1) over a run's scored answers."""

    model_config = ConfigDict(frozen=True)

    answers: int
    words: int
    hits: int
    #: λ: pooled hits over pooled words, the Poisson rate's maximum-likelihood estimate with
    #: each answer's words as its exposure; `None` with no words.
    rate: float | None
    #: Its interval (`LetterAvoidance`'s: the wider of the answer-level and Garwood's, rulings
    #: R87, R99), the low end clipped at 0; `None` with no words. At 0 hits it runs from 0 to
    #: 3.689 / words.
    rate_low: float | None
    rate_high: float | None
    #: W50 = ln 2 / λ, the length at which e^(-λW) is one half; `None` when λ is 0 (no slip
    #: seen: unbounded) or undefined.
    w50: float | None
    #: ln 2 / `rate_high` and ln 2 / `rate_low`: `None` without λ's interval, and `w50_high`
    #: also when `rate_low` is 0 (unbounded above). At 0 hits `w50_low` is still finite, about
    #: 0.19 * words: no clean run claims unbounded vigilance with certainty.
    w50_low: float | None
    w50_high: float | None

    @classmethod
    def from_avoidance(cls, letters: LetterAvoidance) -> "SlipRate":
        """From the shared metrics over the same answers: λ is their hits per word."""

        def per_word(per_100: float | None) -> float | None:
            return None if per_100 is None else per_100 / 100

        rate = letters.hits / letters.words if letters.words else None
        low = per_word(letters.hits_per_100_words_low)
        high = per_word(letters.hits_per_100_words_high)
        return cls(
            answers=letters.answers,
            words=letters.words,
            hits=letters.hits,
            rate=rate,
            rate_low=low,
            rate_high=high,
            w50=_half_length(rate),
            w50_low=_half_length(high),
            w50_high=_half_length(low),
        )
