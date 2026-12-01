"""The benchmark's headline and the criterion that chooses its suites (spec D13, R156-R158).

The headline set (`data/headline.toml`) names the suites whose strict pass@1 the headline
averages, equally weighted, over a model's suites pooled over seeds (`pooling.pool`; turns by
conversation), at one reasoning level: a headline is a subject's (`PooledSuite.subject`,
`model@level`, spec D15 R177). Its interval is `stats.bootstrap_mean_interval` over each suite's
units. The set records each suite's definition, its `pooling.fingerprint`, and a model's result
counts only under that definition. A model without a pooled result for every set suite, or with
one under another definition, or whose runs of a suite depart from the set's run protocol (from
version "3", R161), gets no number, only the suites it is missing, the mismatched and the
off-protocol.

The set is chosen by `criterion` on the reference models' pooled runs at reasoning `high`
(R177), never by hand (R157): a suite enters if no reference model refuses more than
`MAX_REFUSAL` of it, the best scores at most `HEADROOM`, some model reaches `FLOOR`, and two
models' 95% Wilson intervals do not overlap; a label whose models ran different definitions is
not judged. Transforms keep their own headline and never enter this one (R155):
`never_headline`. A new set is a new version; a version's suites never change (R158).

Each language has its own set, in suites of that language only (R194): English's is
`data/headline.toml`, another language's `data/headline.<lang>.toml`, with versions of its own,
each naming a protocol (R205).
"""

import re
import tomllib
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, model_validator

from denckring_bench import exclusions
from denckring_bench.pooling import SUITE_LABELS, PooledSuite, label_lang
from denckring_bench.prompts import PROMPT_LANGS
from denckring_bench.protocol import PROTOCOL_VERSION, versions
from denckring_bench.reasoning import Level
from denckring_bench.stats import bootstrap_mean_interval
from denckring_bench.templates import MalformedTemplateFile, data_dir

#: Each language's shipped set version (`data/headline.toml` for English,
#: `data/headline.<lang>.toml` for another); a test pins each and each version's suites. A
#: language's versions are its own (German's start at "1", R205).
HEADLINE_VERSIONS: dict[str, str] = {"en": "5", "de": "1"}

#: The shipped English set's version.
HEADLINE_VERSION = HEADLINE_VERSIONS["en"]

#: The version before any set is chosen: it has no suites and scores nobody (R158).
UNCHOSEN = "0"

#: Criterion bounds (R157), each inclusive: the largest refusal rate any reference model may
#: have, the largest best strict pass@1, and the smallest best strict pass@1.
MAX_REFUSAL = 0.10
HEADROOM = 0.85
FLOOR = 0.15

#: A `pooling.fingerprint`: 16 lower-case hex digits.
_FINGERPRINT = re.compile(r"[0-9a-f]{16}")

#: The reasoning level the criterion is applied at (spec D15, R177).
CRITERION_LEVEL: Level = "high"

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
    #: Each `pooling.suite_label` whose strict pass@1 the headline averages, with the suite
    #: definition (`pooling.fingerprint`) the set was chosen on, in the file's order.
    suites: dict[str, str]
    #: The models whose pooled runs the criterion chose the suites on.
    reference_models: tuple[str, ...]
    #: The run protocol a model's runs of every headline suite must comply with (R161); versions
    #: English versions before "3" have none; every other language's versions name one (R205).
    protocol: str | None = None

    @property
    def lang(self) -> str:
        """The language of the set's suites (`pooling.label_lang`); version "0", with none,
        is English's."""
        return next((label_lang(label) for label in self.suites), "en")

    @model_validator(mode="after")
    def _a_chosen_set(self) -> "HeadlineSet":
        if self.version == UNCHOSEN:
            if self.suites or self.reference_models:
                raise ValueError(f'version "{UNCHOSEN}" has no suites and no reference models')
            return self
        if not self.suites:
            raise ValueError(f'only version "{UNCHOSEN}" has no suites')
        langs = sorted({label_lang(label) for label in self.suites})
        if len(langs) > 1:
            # Spec D18, R194: a headline averages suites of one language.
            raise ValueError(f"a set is in one language, not {', '.join(langs)} (R194)")
        # English history: its versions before "3" had no protocol (R161). Every other
        # language's versions name one (R205).
        bound = self.lang != "en" or int(self.version) >= 3
        if bound and self.protocol not in versions():
            raise ValueError(
                f'version "{self.version}" names a protocol of {", ".join(versions())} (R161)'
            )
        if not bound and self.protocol is not None:
            raise ValueError("versions before 3 have no protocol")
        if len(set(self.reference_models)) < 2:
            raise ValueError("a chosen set names at least two reference models (R157)")
        unknown = [label for label in self.suites if label not in SUITE_LABELS]
        if unknown:
            raise ValueError(f"{', '.join(unknown)}: not a suite label")
        excluded = [label for label in self.suites if never_headline(label)]
        if excluded:
            raise ValueError(f"{', '.join(excluded)}: {NEVER_HEADLINE_REASON}")
        for label in self.suites:
            for backend in exclusions.load():
                if exclusions.reason(backend, label) is not None:
                    raise ValueError(f"{label}: excluded on {backend} (R164)")
        bad = [label for label, f in self.suites.items() if not _FINGERPRINT.fullmatch(f)]
        if bad:
            raise ValueError(f"{', '.join(bad)}: a fingerprint is 16 lower-case hex digits")
        return self


def _file_name(lang: str) -> str:
    """The file holding `lang`'s headline set: `headline.toml` for English (spec D13),
    `headline.<lang>.toml` for another (R205)."""
    return "headline.toml" if lang == "en" else f"headline.{lang}.toml"


def load_set(lang: str = "en") -> HeadlineSet:
    """`lang`'s shipped headline set, read from its file (`_file_name`). A file whose suites are
    in another language is refused (R194, R205)."""
    name = _file_name(lang)
    text = data_dir().joinpath(name).read_text(encoding="utf-8")
    try:
        chosen = HeadlineSet.model_validate(tomllib.loads(text))
    except ValueError as error:
        raise MalformedTemplateFile(f"{name}: {error}") from error
    if chosen.suites and chosen.lang != lang:
        raise MalformedTemplateFile(f"{name}: its suites are in {chosen.lang}, not {lang} (R205)")
    return chosen


def load_sets() -> dict[str, HeadlineSet]:
    """Every shipped headline set keyed by language, English first, then each prompt language
    (`prompts.PROMPT_LANGS`) whose file ships (R205)."""
    sets = {"en": load_set()}
    for lang in PROMPT_LANGS:
        if lang != "en" and data_dir().joinpath(_file_name(lang)).is_file():
            sets[lang] = load_set(lang)
    return sets


def title(lang: str) -> str:
    """How a line names `lang`'s headline: `headline` for English, `headline-<lang>` for another
    (R205)."""
    return "headline" if lang == "en" else f"headline-{lang}"


class Headline(BaseModel):
    """One subject's headline under one set."""

    model_config = ConfigDict(frozen=True)

    #: The model and reasoning level (`PooledSuite.subject`, R177).
    subject: str
    #: The set's language (`HeadlineSet.lang`, R205).
    lang: str
    version: str
    provisional: bool
    #: The equal-weight mean of the set's suites' strict pass@1 and its bootstrap interval;
    #: `None` while a suite is missing or mismatched.
    mean: float | None
    low: float | None
    high: float | None
    #: Headline suites with no pooled result for this model (or one with no unit), in set order.
    missing: tuple[str, ...]
    #: Headline suites this model ran under another definition than the set records (its
    #: pooled `fingerprint` differs), in set order: not comparable, so not scored.
    mismatched: tuple[str, ...] = ()
    #: Headline suites whose runs depart from the set's run protocol (R161), in set order:
    #: not comparable, so not scored. Empty under a set with no protocol.
    off_protocol: tuple[str, ...] = ()


def _departures_under(suite: PooledSuite, version: str) -> tuple[str, ...]:
    """The suite's departures from protocol `version`: a set is judged by the protocol it names
    (R161), never by another."""
    if version not in suite.departures_by_protocol:
        raise ValueError(f"{suite.subject} {suite.label}: no departures from protocol {version}")
    return suite.departures_by_protocol[version]


def headline(subject: str, pooled: list[PooledSuite], chosen: HeadlineSet) -> Headline:
    """`subject`'s headline over `chosen`'s suites, from its entries in `pooled` (R177)."""
    own = {suite.label: suite for suite in pooled if suite.subject == subject}
    missing = tuple(label for label in chosen.suites if label not in own or not own[label].units)
    mismatched = tuple(
        label
        for label, recorded in chosen.suites.items()
        if label not in missing and own[label].fingerprint != recorded
    )
    off_protocol = tuple(
        label
        for label in chosen.suites
        if chosen.protocol is not None
        and label not in missing
        and label not in mismatched
        and _departures_under(own[label], chosen.protocol)
    )
    mean = low = high = None
    if not missing and not mismatched and not off_protocol:
        units = {label: own[label].units for label in chosen.suites}
        mean = sum(sum(u) / len(u) for u in units.values()) / len(units)
        interval = bootstrap_mean_interval(units)
        if interval is not None:
            low, high = interval
    return Headline(
        subject=subject,
        lang=chosen.lang,
        version=chosen.version,
        provisional=chosen.provisional,
        mean=mean,
        low=low,
        high=high,
        missing=missing,
        mismatched=mismatched,
        off_protocol=off_protocol,
    )


class Verdict(BaseModel):
    """One suite against the criterion's four clauses (R157)."""

    model_config = ConfigDict(frozen=True)

    label: str
    #: The suite definition every judged model ran (`pooling.fingerprint`): what a set built
    #: from this verdict records.
    fingerprint: str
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
        fingerprint=suites[0].fingerprint,
        refusal_ok=all((s.aggregates.refusal_rate or 0.0) <= MAX_REFUSAL for s in suites),
        headroom_ok=bool(rates) and max(rates) <= HEADROOM,
        floor_ok=any(rate >= FLOOR for rate in rates),
        separates=any(low > high for low, _ in intervals for _, high in intervals),
    )


def _at_criterion_level(pooled: Iterable[PooledSuite]) -> list[PooledSuite]:
    """The suites pooled at `CRITERION_LEVEL` (R177): the criterion sees no other."""
    return [suite for suite in pooled if suite.level == CRITERION_LEVEL]


#: Why the criterion passes by a subject pooled at another level only (R177).
OFF_LEVEL_REASON = f"not pooled at reasoning {CRITERION_LEVEL} (R177)"


def not_at_criterion_level(pooled: list[PooledSuite]) -> dict[str, str]:
    """The subjects (`model@level`) the criterion passes by, each with why: pooled at a level
    other than `CRITERION_LEVEL`, in subject order."""
    return {
        subject: OFF_LEVEL_REASON
        for subject in sorted({s.subject for s in pooled if s.level != CRITERION_LEVEL})
    }


def without_criterion_level(pooled: list[PooledSuite]) -> list[str]:
    """The models with no suite pooled at `CRITERION_LEVEL`: they leave the criterion's
    reference set (R177), sorted."""
    at_level = {s.model_id for s in _at_criterion_level(pooled)}
    return sorted({s.model_id for s in pooled} - at_level)


def criterion(pooled: list[PooledSuite]) -> list[Verdict]:
    """One verdict per label pooled at `CRITERION_LEVEL` (R177) for at least two models under one
    definition and not `never_headline`, in label order; each model is a reference model (pass
    only theirs)."""
    skipped = unjudged(pooled)
    return [
        _verdict(label, suites)
        for label, suites in _by_label(_at_criterion_level(pooled)).items()
        if label not in skipped
    ]


def unjudged(pooled: list[PooledSuite]) -> dict[str, str]:
    """The labels pooled at `CRITERION_LEVEL` that `criterion` gives no verdict, each with why:
    never a headline suite (R155), excluded for a provider (R164), run off the newest protocol
    (R165), pooled for one model only, or run under different definitions by different models.
    A label pooled at other levels only is not the criterion's (R177)."""
    reasons: dict[str, str] = {}
    for label, suites in _by_label(_at_criterion_level(pooled)).items():
        models = sorted({s.model_id for s in suites})
        if never_headline(label):
            reasons[label] = NEVER_HEADLINE_REASON
        elif backend := next(
            (b for b in exclusions.load() if exclusions.reason(b, label) is not None), None
        ):
            reasons[label] = f"excluded on {backend} (R164)"
        elif off := sorted({s.model_id for s in suites if s.departures}):
            reasons[label] = f"run off protocol {PROTOCOL_VERSION} by {', '.join(off)}"
        elif len(models) < 2:
            reasons[label] = (
                f"pooled for {len(models)} model ({', '.join(models)}); "
                "the criterion needs at least 2"
            )
        elif len({s.fingerprint for s in suites}) > 1:
            prints = ", ".join(f"{s.model_id}={s.fingerprint}" for s in suites)
            reasons[label] = f"suite differs across models (fingerprints {prints})"
    return reasons
