"""Pooling runs over seeds (spec D13, ruling R150).

A run stays one seed (D7). `pool` groups saved runs by model, reasoning level
(`reasoning.level_of`, spec D15 R177) and suite (`suite_label`), refuses a group whose manifests
differ in anything a second seed does not change (`PER_RUN_FIELDS`, `PER_RUN_NESTED`) or that
repeats a seed, and recomputes the suite's own aggregates from the concatenated records with the
same `Aggregates.from_records` a run uses, so a pooled number means exactly what a run's number
means. Beside them it keeps the headline units (`strict_units`), their strict pass rate with its
Wilson interval, and each seed's own rate: the spread across seeds.

With `--samples` K > 1 (spec D16, ruling R180) a unit is the mean of its instance's K sample
verdicts, averaged within one run (never across runs by key, which a fixture suite's seeds
repeat); the interval is then Wilson's over the units with their sum as the successes, and
`sampling_share` says how much of the units' variance is the sampling's.

Each pooled suite also carries a `fingerprint`: its manifest less the per-run and the
model-specific fields (`MODEL_FIELDS`, `MODEL_NESTED`), hashed. Two models' results of one label
compare only under one fingerprint (the headline, R156-R158); a manifest field added later is
suite-defining unless it is listed here. A manifest with `checker_versions` (R183) also leaves out
`RECORD_FIELDS` (package versions): the checker versions pin what decides a verdict instead.
"""

import hashlib
import json
import math
import statistics
from collections import Counter
from collections.abc import Iterable
from typing import Any, get_args

from denckring import Lang
from pydantic import BaseModel, ConfigDict, model_validator

from denckring_bench.composition import COMPOSE_SIZES, Composite
from denckring_bench.levels import LEVELS
from denckring_bench.manifest import (
    Aggregates,
    InstanceRecord,
    Manifest,
    RunResult,
    conversation_passed,
    passed,
)
from denckring_bench.mint import Instance
from denckring_bench.prices import record_completions
from denckring_bench.prompts import PROMPT_LANGS
from denckring_bench.protocol import PROTOCOL_VERSION, departures, load, versions
from denckring_bench.reasoning import Level, level_of
from denckring_bench.stats import wilson_interval
from denckring_bench.turns import is_control, is_conversation


class IncompatibleRuns(ValueError):
    """Runs grouped together that are not seeds of one experiment."""


#: Manifest fields a run of another seed may differ in; everything else must match. `seed` is
#: what pooling varies, `started_at` and `finished_at` are when that run began and ended, and
#: `rescored_from` names that seed's own source file (R185).
PER_RUN_FIELDS: frozenset[str] = frozenset({"seed", "started_at", "finished_at", "rescored_from"})

#: Per-run values nested in a manifest field otherwise compared whole: a replay of each seed
#: (`first_answers_from`, spec D11 §4) names that seed's own source run, so the source's start
#: time and records digest cannot match, while its model and dropped thinking must.
PER_RUN_NESTED: dict[str, frozenset[str]] = {
    "first_answers_from": frozenset({"started_at", "records_sha256"}),
}

#: Manifest fields that say who answered and on what, not what was asked: two models' runs of
#: one suite differ in them, so `fingerprint` leaves them out (with the per-run fields).
MODEL_FIELDS: frozenset[str] = frozenset(
    {
        "model_id",
        "backend",
        "sampling",
        "call_seed_rule",
        "python_version",
        "upstream_source",
        "bench_source",
    }
)

#: Manifest fields that say how precisely a suite was measured, not what it is: `fingerprint`
#: leaves them out, while seeds still pool only when they match (`_check`). `samples` (R180).
PRECISION_FIELDS: frozenset[str] = frozenset({"samples"})

#: Manifest fields that record what was installed, not what decides a verdict: a manifest with
#: `checker_versions` (D17, R183) pins each row's checker version instead, so `fingerprint`
#: leaves these out. A manifest without it keeps its pre-D17 fingerprint.
RECORD_FIELDS: frozenset[str] = frozenset({"denckring_provenance"})

#: The model-specific values nested in a manifest field otherwise suite-defining: a replay's
#: source run is the replaying model's own, and whether its thinking was dropped is its
#: provider's. That a run is a replay still counts.
MODEL_NESTED: dict[str, frozenset[str]] = {
    "first_answers_from": frozenset({"model_id", "thinking"}),
}


def _suites() -> tuple[str, ...]:
    """The manifest's `suite` vocabulary, from its annotation."""
    literal = next(
        a for a in get_args(Manifest.model_fields["suite"].annotation) if a is not type(None)
    )
    return tuple(str(name) for name in get_args(literal))


#: The English labels: what `suite_label` returns for an English run.
_ENGLISH_LABELS: frozenset[str] = frozenset(
    {f"{kind}-{level}" for kind in ("constraints", "transforms") for level in LEVELS}
    | {f"compose{k}-{level}" for k in COMPOSE_SIZES for level in LEVELS}
    | {"lipograms-length"}
    | {suite for suite in _suites() if suite != "transforms"}
)

#: Every label `suite_label` can return: the English ones, and each again with the suffix of
#: every other language the bench has prompts for (spec D18, R194).
SUITE_LABELS: frozenset[str] = _ENGLISH_LABELS | frozenset(
    f"{label}-{lang}" for label in _ENGLISH_LABELS for lang in PROMPT_LANGS if lang != "en"
)


def label_of(
    suite: str | None, level: str, compose: int | None, ladder: str | None, lang: Lang
) -> str:
    """The label of a suite given as plain values (a manifest's, or `run`'s options). An
    English label carries no language; any other gets `-<lang>` appended (spec D18, R194), so
    two languages' runs never pool."""
    if suite in (None, "constraints"):
        kind = "constraints" if compose is None else f"compose{compose}"
        label = f"{kind}-{level}"
    elif suite == "transforms":
        label = f"transforms-{level}"
    elif suite == "lipograms" and ladder == "length":
        label = "lipograms-length"
    else:
        label = suite
    return label if lang == "en" else f"{label}-{lang}"


def label_lang(label: str) -> Lang:
    """The language of a `suite_label`: the suffix `label_of` appended, else English."""
    for lang in PROMPT_LANGS:
        if lang != "en" and label.endswith(f"-{lang}"):
            return lang
    return "en"


def suite_label(manifest: Manifest) -> str:
    """`constraints-easy`, `compose2-hard`, `transforms-easy`, `lipograms`,
    `lipograms-length`, `chronogram`, `vigilance`, `turns`, `positions`; a non-English run's
    with its language appended (`lipograms-de`, R194)."""
    return label_of(
        manifest.suite, manifest.level, manifest.compose, manifest.lipogram_ladder, manifest.lang
    )


def unit_key(record: InstanceRecord) -> str:
    """The unit's stable key (R178): the first 16 hex digits of the SHA-256 of its instance's
    canonical JSON. Two models answering one seed's suite get the same key for the same task,
    so their units pair; the model never enters it."""
    return instance_key(record.instance)


def instance_key(instance: Instance | Composite) -> str:
    """`unit_key` of a record of `instance`; `rescore` keys a re-minted plan with it (R185)."""
    text = json.dumps(
        instance.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def unit_row(record: InstanceRecord) -> str:
    """The unit's cluster (R178): the row's `procedure_id`, or a composite's component ids
    joined by `+`."""
    instance = record.instance
    if isinstance(instance, Instance):
        return instance.procedure_id
    return "+".join(c.procedure_id for c in instance.components)


def sampled_units(records: list[InstanceRecord]) -> list[tuple[list[bool], str, str]]:
    """One `(sample verdicts, key, row)` per headline unit (an instance; a conversation for
    turns) of one run's `records`, in record order: unscored counted as failed. A turns run's
    controls are not units.

    The k-th record of each sample index (`InstanceRecord.sample`; `None` in a run of one
    sample) is a sample of the k-th unit (R180): samples group by their place in the run, never
    by key, which a fixture suite repeats. A sample whose key is not its unit's raises
    `ValueError`."""
    units: list[tuple[list[bool], str, str]] = []
    seen: Counter[int | None] = Counter()
    for record in records:
        instance = record.instance
        if isinstance(instance, Instance) and is_conversation(instance):
            verdict = conversation_passed(record)
        elif not (isinstance(instance, Instance) and is_control(instance)):
            verdict = passed(record.reports, record.length)
        else:
            continue
        key, index = unit_key(record), seen[record.sample]
        seen[record.sample] += 1
        if index == len(units):
            units.append(([verdict], key, unit_row(record)))
        elif index < len(units) and units[index][1] == key:
            units[index][0].append(verdict)
        else:
            raise ValueError(
                f"sample {record.sample} of unit {index} ({key}) is not that unit's instance"
            )
    return units


def keyed_units(records: list[InstanceRecord]) -> list[tuple[float, str, str]]:
    """One `(verdict, key, row)` per headline unit of one run's `records` (`sampled_units`):
    the mean of its sample verdicts, 1.0 or 0.0 in a run of one sample."""
    return [
        (sum(verdicts) / len(verdicts), key, row) for verdicts, key, row in sampled_units(records)
    ]


def strict_units(records: list[InstanceRecord]) -> list[float]:
    """One verdict per headline unit (an instance; a conversation for turns) of one run, the
    mean of its samples' (R180), unscored counted as failed: its mean is the run's
    `pass_at_1_strict` (turns: `conversations.pass_at_1_strict`). A turns run's controls are not
    units."""
    return [verdict for verdict, _, _ in keyed_units(records)]


def sampling_share(units: list[list[bool]]) -> float | None:
    """The sampling part of the unit verdicts' variance (R180), by the one-way random-effects
    split of K samples per unit: the within-unit variance σw² is the mean over units of
    `p (1 - p) K / (K - 1)` (p a unit's mean, its unbiased binomial variance), the instance
    variance σb² is `max(0, var(unit means) - σw² / K)` (the n - 1 variance, less what sampling
    alone puts into a mean of K), and the share is `σw² / (σw² + σb²)`, in [0, 1]. One unit
    has no instance variance (σb² = 0). `None` at K = 1 and when σw² and σb² are both 0 (fix
    round 1, ruling I3); a unit of another K than the first raises `ValueError`."""
    if not units or len(units[0]) < 2:
        return None
    k = len(units[0])
    if any(len(verdicts) != k for verdicts in units):
        raise ValueError(f"every unit needs {k} samples")
    means = [sum(verdicts) / k for verdicts in units]
    within = math.fsum(p * (1 - p) * k / (k - 1) for p in means) / len(means)
    spread = statistics.variance(means) if len(means) > 1 else 0.0
    between = max(0.0, spread - within / k)
    if within + between == 0:
        return None
    return within / (within + between)


class PooledSuite(BaseModel):
    """One model's runs of one suite at one reasoning level, pooled over seeds."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    #: The runs' reasoning level (`reasoning.level_of`, R177); `None` for runs with none.
    level: Level | None = None
    #: `suite_label` of the runs' manifests.
    label: str
    #: The pooled runs' seeds, ascending; the records are concatenated in this order.
    seeds: tuple[int, ...]
    #: `Aggregates.from_records` over every seed's records, at the runs' `repair_rounds`.
    aggregates: Aggregates
    #: `strict_units` over every seed's records, in seed order: each unit's verdict, with
    #: `samples` K > 1 the mean of its samples' (R180).
    units: list[float]
    #: Each unit's key (`unit_key`) and cluster (`unit_row`), parallel to `units` (R178): what
    #: pairs two models' units of one seed.
    unit_keys: list[str]
    unit_rows: list[str]
    #: The mean of `units` and its Wilson interval (`stats.wilson_interval`), with `samples`
    #: K > 1 over the units with their fractional sum as the successes (R180); `None` with no
    #: unit.
    strict: float | None
    strict_low: float | None
    strict_high: float | None
    #: Each seed's own strict pass rate over its units: the spread across seeds.
    per_seed_strict: dict[int, float | None]
    #: `fingerprint` of the runs' manifests: equal across models exactly when they ran the
    #: same suite definition.
    fingerprint: str
    #: The runs' `backend.name` (`unknown` for a run that recorded none).
    backend: str
    #: Call latency over every completion of the runs (repairs and later turns included, R175):
    #: the median and the nearest-rank 95th percentile; `None` with no completion.
    latency_median: float | None = None
    latency_p95: float | None = None
    #: The median time to the first streamed chunk over the completions that report it.
    first_token_median: float | None = None
    #: Mean thinking tokens per completion over those that report a count; `None` if none does.
    thinking_per_answer: float | None = None
    #: How the first run's recorded settings differ from the newest run protocol
    #: (`protocol.departures`, R160); empty when it complies. Seeds share sampling and backend
    #: (`_check`), so the first run speaks for all.
    departures: tuple[str, ...]
    #: The same, against every protocol version (a headline set is judged by its own, R161).
    departures_by_protocol: dict[str, tuple[str, ...]]
    #: The runs' `samples` K (R180); 1 for runs that recorded none.
    samples: int = 1
    #: `sampling_share` of the units' sample verdicts; `None` at K = 1.
    sampling_share: float | None = None

    @model_validator(mode="after")
    def _parallel_units(self) -> "PooledSuite":
        if not len(self.units) == len(self.unit_keys) == len(self.unit_rows):
            raise ValueError("units, unit_keys and unit_rows are not parallel")
        return self

    @model_validator(mode="after")
    def _every_protocol(self) -> "PooledSuite":
        known = set(versions())
        if set(self.departures_by_protocol) != known:
            raise ValueError(
                f"departures_by_protocol names protocols {sorted(self.departures_by_protocol)}, "
                f"not every version {sorted(known)}"
            )
        if self.departures != self.departures_by_protocol[PROTOCOL_VERSION]:
            raise ValueError(f"departures are not those from protocol {PROTOCOL_VERSION}")
        return self

    @property
    def subject(self) -> str:
        """What a result is of: `model@level` (`gpt-oss:20b@medium`), or the model alone for
        runs with no level (R177)."""
        return subject_of(self.model_id, self.level)


def nearest_rank(values: list[float], q: float) -> float | None:
    """The `q`-quantile (0 < q <= 1) by the nearest-rank method: the value at rank
    ceil(q * n) of the sorted values. Over fewer than 1/(1-q) values it is the largest."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1]


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _mean(units: list[float]) -> float | None:
    return sum(units) / len(units) if units else None


def _comparable(manifest: Manifest) -> dict[str, Any]:
    """`manifest` as a dict without its per-run values."""
    data = manifest.model_dump(mode="json")
    for field, nested in PER_RUN_NESTED.items():
        if isinstance(data.get(field), dict):
            data[field] = {k: v for k, v in data[field].items() if k not in nested}
    return {k: v for k, v in data.items() if k not in PER_RUN_FIELDS}


def fingerprint(manifest: Manifest) -> str:
    """The suite definition `manifest` ran: the first 16 hex digits of the SHA-256 of its
    canonical JSON less the per-run fields, the model's (`MODEL_FIELDS`, `MODEL_NESTED`) and
    the precision's (`PRECISION_FIELDS`). A manifest with `checker_versions` (R183) also leaves
    out `RECORD_FIELDS`, the package versions its checker versions replace; one without keeps
    the formula it had."""
    left_out = MODEL_FIELDS | PRECISION_FIELDS
    if manifest.checker_versions is not None:
        left_out |= RECORD_FIELDS
    data = {k: v for k, v in _comparable(manifest).items() if k not in left_out}
    for field, nested in MODEL_NESTED.items():
        if isinstance(data.get(field), dict):
            data[field] = {k: v for k, v in data[field].items() if k not in nested}
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _check(subject: str, label: str, runs: list[RunResult]) -> None:
    """Refuse a group that repeats a seed or whose manifests differ beyond the per-run fields."""
    seen: set[int] = set()
    for result in runs:
        seed = result.manifest.seed
        if seed in seen:
            raise IncompatibleRuns(f"{subject} {label}: seed {seed} is given more than once")
        seen.add(seed)
    first = _comparable(runs[0].manifest)
    for result in runs[1:]:
        other = _comparable(result.manifest)
        differ = sorted(k for k in first.keys() | other.keys() if first.get(k) != other.get(k))
        if differ:
            raise IncompatibleRuns(
                f"{subject} {label}: seeds {runs[0].manifest.seed} and {result.manifest.seed} "
                f"differ in {', '.join(differ)}, not only in the per-run fields"
            )


def _pool_group(
    model_id: str, level: Level | None, label: str, runs: list[RunResult]
) -> PooledSuite:
    runs = sorted(runs, key=lambda r: r.manifest.seed)
    records = [record for result in runs for record in result.records]
    # R180: a unit's samples are averaged within its own run, never across runs by key.
    sampled = [unit for result in runs for unit in sampled_units(result.records)]
    keyed = [(sum(v) / len(v), key, row) for v, key, row in sampled]
    units = [verdict for verdict, _, _ in keyed]
    samples = runs[0].manifest.samples or 1
    # R180, fix round 2 (the user's ruling): at K > 1 Wilson over the units with sum(units)
    # successes; a bootstrap is zero-width when every unit passes or every unit fails.
    passes = int(sum(units)) if samples == 1 else sum(units)
    interval = wilson_interval(passes, len(units))
    calls = [c for record in records for c in record_completions(record)]
    latencies = [c.latency_s for c in calls]
    thinking = [c.thinking_tokens for c in calls if c.thinking_tokens is not None]
    return PooledSuite(
        model_id=model_id,
        level=level,
        label=label,
        seeds=tuple(r.manifest.seed for r in runs),
        aggregates=Aggregates.from_records(records, repair_rounds=runs[0].manifest.repair_rounds),
        units=units,
        unit_keys=[key for _, key, _ in keyed],
        unit_rows=[row for _, _, row in keyed],
        strict=_mean(units),
        strict_low=None if interval is None else interval[0],
        strict_high=None if interval is None else interval[1],
        per_seed_strict={r.manifest.seed: _mean(strict_units(r.records)) for r in runs},
        latency_median=_median(latencies),
        latency_p95=nearest_rank(latencies, 0.95),
        first_token_median=_median([c.first_token_s for c in calls if c.first_token_s is not None]),
        thinking_per_answer=sum(thinking) / len(thinking) if thinking else None,
        fingerprint=fingerprint(runs[0].manifest),
        backend=backend.name if (backend := runs[0].manifest.backend) else "unknown",
        departures=departures(runs[0].manifest),
        departures_by_protocol={v: departures(runs[0].manifest, load(v)) for v in versions()},
        samples=samples,
        sampling_share=sampling_share([v for v, _, _ in sampled]) if samples > 1 else None,
    )


_Key = tuple[str, Level | None, str]


def _groups(results: Iterable[RunResult]) -> dict[_Key, list[RunResult]]:
    groups: dict[_Key, list[RunResult]] = {}
    for result in results:
        m = result.manifest
        groups.setdefault((m.model_id, level_of(m), suite_label(m)), []).append(result)
    # No level sorts first, before the level names.
    return dict(sorted(groups.items(), key=lambda item: (item[0][0], item[0][1] or "", item[0][2])))


def subject_of(model_id: str, level: Level | None) -> str:
    return model_id if level is None else f"{model_id}@{level}"


def pool(results: list[RunResult]) -> list[PooledSuite]:
    """Group by (model_id, `reasoning.level_of`, suite_label) (R177); refuse a group whose
    manifests differ outside PER_RUN_FIELDS or that repeats a seed (`IncompatibleRuns`); pool
    each group."""
    groups = _groups(results)
    for (model_id, level, label), runs in groups.items():
        _check(subject_of(model_id, level), label, runs)
    return [_pool_group(*key, runs) for key, runs in groups.items()]
