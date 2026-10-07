"""The benchmark's headline and the criterion that chooses its suites (spec D13, R156-R158).

The headline set (`data/headline.toml`) names the suites whose strict pass@1 the headline
averages, equally weighted, over a model's suites pooled over seeds (`pooling.pool`; turns by
conversation). Its interval is `stats.bootstrap_mean_interval` over each suite's units. A model
without a pooled result for every set suite gets no number, only the suites it is missing.

The set is chosen by `criterion` on the reference models' pooled runs, never by hand (R157): a
suite enters if no reference model refuses more than `MAX_REFUSAL` of it, the best scores at
most `HEADROOM`, some model reaches `FLOOR`, and two models' 95% Wilson intervals do not
overlap. Transforms keep their own headline and never enter this one (R155): `never_headline`.
A new set is a new version; a version's suites never change (R158).
"""

import tomllib
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, model_validator

from denckring_bench.pooling import PooledSuite
from denckring_bench.stats import bootstrap_mean_interval
from denckring_bench.templates import MalformedTemplateFile, data_dir

#: The shipped set's version (`data/headline.toml`); a test pins it and each version's suites.
HEADLINE_VERSION = "0"

#: The version before any set is chosen: it has no suites and scores nobody (R158).
UNCHOSEN = "0"

#: Criterion bounds (R157), each inclusive: the largest refusal rate any reference model may
#: have, the largest best strict pass@1, and the smallest best strict pass@1.
MAX_REFUSAL = 0.10
HEADROOM = 0.85
FLOOR = 0.15

#: Why `never_headline` labels get no verdict (R155).
NEVER_HEADLINE_REASON = "never a headline suite (R155)"


def never_headline(label: str) -> bool:
    """Whether the suite labelled `label` may never enter the headline: the transforms suites
    (`transforms-easy`, `transforms-hard`), which keep their own headline (spec D13, R155)."""
    return label.startswith("transforms-")


class HeadlineSet(BaseModel):
    """One version of the headline set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    #: Chosen without every reference model the final set will have (R158: version "1").
    provisional: bool
    #: `pooling.suite_label`s whose strict pass@1 the headline averages.
    suites: tuple[str, ...]
    #: The models whose pooled runs the criterion chose the suites on.
    reference_models: tuple[str, ...]

    @model_validator(mode="after")
    def _only_the_unchosen_version_is_empty(self) -> "HeadlineSet":
        if (self.version == UNCHOSEN) != (not self.suites):
            raise ValueError(f'version "{UNCHOSEN}" and only it has no suites')
        if len(set(self.suites)) != len(self.suites):
            raise ValueError("a headline suite is listed more than once")
        excluded = [label for label in self.suites if never_headline(label)]
        if excluded:
            raise ValueError(f"{', '.join(excluded)}: {NEVER_HEADLINE_REASON}")
        return self


def load_set() -> HeadlineSet:
    """The shipped headline set, read from `data/headline.toml`."""
    text = data_dir().joinpath("headline.toml").read_text(encoding="utf-8")
    try:
        return HeadlineSet.model_validate(tomllib.loads(text))
    except ValueError as error:
        raise MalformedTemplateFile(f"headline.toml: {error}") from error


class Headline(BaseModel):
    """One model's headline under one set."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    version: str
    provisional: bool
    #: The equal-weight mean of the set's suites' strict pass@1 and its bootstrap interval;
    #: `None` while a suite is missing.
    mean: float | None
    low: float | None
    high: float | None
    #: Headline suites with no pooled result for this model (or one with no unit), in set order.
    missing: tuple[str, ...]


def headline(model_id: str, pooled: list[PooledSuite], chosen: HeadlineSet) -> Headline:
    """`model_id`'s headline over `chosen`'s suites, from its entries in `pooled`."""
    own = {suite.label: suite for suite in pooled if suite.model_id == model_id}
    missing = tuple(label for label in chosen.suites if label not in own or not own[label].units)
    mean = low = high = None
    if not missing:
        units = {label: own[label].units for label in chosen.suites}
        mean = sum(sum(u) / len(u) for u in units.values()) / len(units)
        interval = bootstrap_mean_interval(units)
        if interval is not None:
            low, high = interval
    return Headline(
        model_id=model_id,
        version=chosen.version,
        provisional=chosen.provisional,
        mean=mean,
        low=low,
        high=high,
        missing=missing,
    )


class Verdict(BaseModel):
    """One suite against the criterion's four clauses (R157)."""

    model_config = ConfigDict(frozen=True)

    label: str
    #: No model refuses more than `MAX_REFUSAL` (an unknown refusal rate counts as 0).
    refusal_ok: bool
    #: The best strict pass@1 is at most `HEADROOM`.
    headroom_ok: bool
    #: Some model's strict pass@1 is at least `FLOOR`.
    floor_ok: bool
    #: Some pair of models' Wilson intervals do not overlap (`low_i > high_j`).
    separates: bool

    @property
    def enters(self) -> bool:
        """The suite enters the headline set: every clause holds."""
        return self.refusal_ok and self.headroom_ok and self.floor_ok and self.separates


def _by_label(pooled: Iterable[PooledSuite]) -> dict[str, list[PooledSuite]]:
    groups: dict[str, list[PooledSuite]] = {}
    for suite in pooled:
        groups.setdefault(suite.label, []).append(suite)
    return dict(sorted(groups.items()))


def _verdict(label: str, suites: list[PooledSuite]) -> Verdict:
    rates = [s.strict for s in suites if s.strict is not None]
    intervals = [
        (s.strict_low, s.strict_high)
        for s in suites
        if s.strict_low is not None and s.strict_high is not None
    ]
    return Verdict(
        label=label,
        refusal_ok=all((s.aggregates.refusal_rate or 0.0) <= MAX_REFUSAL for s in suites),
        headroom_ok=bool(rates) and max(rates) <= HEADROOM,
        floor_ok=any(rate >= FLOOR for rate in rates),
        separates=any(low > high for low, _ in intervals for _, high in intervals),
    )


def criterion(pooled: list[PooledSuite]) -> list[Verdict]:
    """One verdict per label pooled for at least two models and not `never_headline`, in label
    order; each model is a reference model (pass only theirs)."""
    skipped = unjudged(pooled)
    return [
        _verdict(label, suites)
        for label, suites in _by_label(pooled).items()
        if label not in skipped
    ]


def unjudged(pooled: list[PooledSuite]) -> dict[str, str]:
    """The labels `criterion` gives no verdict, each with why: never a headline suite (R155),
    or pooled for one model only."""
    reasons: dict[str, str] = {}
    for label, suites in _by_label(pooled).items():
        models = sorted({s.model_id for s in suites})
        if never_headline(label):
            reasons[label] = NEVER_HEADLINE_REASON
        elif len(models) < 2:
            reasons[label] = (
                f"pooled for {len(models)} model ({', '.join(models)}); "
                "the criterion needs at least 2"
            )
    return reasons
