"""Pooling runs over seeds (spec D13, ruling R150).

A run stays one seed (D7). `pool` groups saved runs by model and suite (`suite_label`), refuses a
group whose manifests differ in anything a second seed does not change (`PER_RUN_FIELDS`,
`PER_RUN_NESTED`) or that repeats a seed, and recomputes the suite's own aggregates from the
concatenated records with the same `Aggregates.from_records` a run uses, so a pooled number
means exactly what a run's number means. Beside them it keeps the headline units
(`strict_units`), their strict pass rate with its Wilson interval, and each seed's own rate:
the spread across seeds.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from denckring_bench.manifest import (
    Aggregates,
    InstanceRecord,
    Manifest,
    RunResult,
    conversation_passed,
    passed,
)
from denckring_bench.mint import Instance
from denckring_bench.stats import wilson_interval
from denckring_bench.turns import is_control, is_conversation


class IncompatibleRuns(ValueError):
    """Runs grouped together that are not seeds of one experiment."""


#: Manifest fields a run of another seed may differ in; everything else must match. `seed` is
#: what pooling varies, and `started_at` is when that run began.
PER_RUN_FIELDS: frozenset[str] = frozenset({"seed", "started_at"})

#: Per-run values nested in a manifest field otherwise compared whole: a replay of each seed
#: (`first_answers_from`, spec D11 §4) names that seed's own source run, so the source's start
#: time and records digest cannot match, while its model and dropped thinking must.
PER_RUN_NESTED: dict[str, frozenset[str]] = {
    "first_answers_from": frozenset({"started_at", "records_sha256"}),
}


def suite_label(manifest: Manifest) -> str:
    """`constraints-easy`, `compose2-hard`, `transforms-easy`, `lipograms`,
    `lipograms-length`, `chronogram`, `vigilance`, `turns`, `positions`."""
    suite = manifest.suite
    if suite in (None, "constraints"):
        kind = "constraints" if manifest.compose is None else f"compose{manifest.compose}"
        return f"{kind}-{manifest.level}"
    if suite == "transforms":
        return f"transforms-{manifest.level}"
    if suite == "lipograms" and manifest.lipogram_ladder == "length":
        return "lipograms-length"
    return suite


def strict_units(records: list[InstanceRecord]) -> list[bool]:
    """One verdict per headline unit (an instance; a conversation for turns), unscored counted
    as failed: its mean is the run's `pass_at_1_strict` (turns:
    `conversations.pass_at_1_strict`). A turns run's controls are not units."""
    units: list[bool] = []
    for record in records:
        instance = record.instance
        if isinstance(instance, Instance) and is_conversation(instance):
            units.append(conversation_passed(record))
        elif not (isinstance(instance, Instance) and is_control(instance)):
            units.append(passed(record.reports, record.length))
    return units


class PooledSuite(BaseModel):
    """One model's runs of one suite, pooled over seeds."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    #: `suite_label` of the runs' manifests.
    label: str
    #: The pooled runs' seeds, ascending; the records are concatenated in this order.
    seeds: tuple[int, ...]
    #: `Aggregates.from_records` over every seed's records, at the runs' `repair_rounds`.
    aggregates: Aggregates
    #: `strict_units` over every seed's records, in seed order.
    units: list[bool]
    #: The mean of `units` and its Wilson interval (`stats.wilson_interval`); `None` with no
    #: unit.
    strict: float | None
    strict_low: float | None
    strict_high: float | None
    #: Each seed's own strict pass rate over its units: the spread across seeds.
    per_seed_strict: dict[int, float | None]


def _mean(units: list[bool]) -> float | None:
    return sum(units) / len(units) if units else None


def _comparable(manifest: Manifest) -> dict[str, Any]:
    """`manifest` as a dict without its per-run values."""
    data = manifest.model_dump(mode="json")
    for field, nested in PER_RUN_NESTED.items():
        if isinstance(data.get(field), dict):
            data[field] = {k: v for k, v in data[field].items() if k not in nested}
    return {k: v for k, v in data.items() if k not in PER_RUN_FIELDS}


def _check(model_id: str, label: str, runs: list[RunResult]) -> None:
    """Refuse a group that repeats a seed or whose manifests differ beyond the per-run fields."""
    seen: set[int] = set()
    for result in runs:
        seed = result.manifest.seed
        if seed in seen:
            raise IncompatibleRuns(f"{model_id} {label}: seed {seed} is given more than once")
        seen.add(seed)
    first = _comparable(runs[0].manifest)
    for result in runs[1:]:
        other = _comparable(result.manifest)
        differ = sorted(k for k in first.keys() | other.keys() if first.get(k) != other.get(k))
        if differ:
            raise IncompatibleRuns(
                f"{model_id} {label}: seeds {runs[0].manifest.seed} and {result.manifest.seed} "
                f"differ in {', '.join(differ)}, not only in the per-run fields"
            )


def _pool_group(model_id: str, label: str, runs: list[RunResult]) -> PooledSuite:
    runs = sorted(runs, key=lambda r: r.manifest.seed)
    records = [record for result in runs for record in result.records]
    units = strict_units(records)
    wilson = wilson_interval(sum(units), len(units))
    return PooledSuite(
        model_id=model_id,
        label=label,
        seeds=tuple(r.manifest.seed for r in runs),
        aggregates=Aggregates.from_records(records, repair_rounds=runs[0].manifest.repair_rounds),
        units=units,
        strict=_mean(units),
        strict_low=None if wilson is None else wilson[0],
        strict_high=None if wilson is None else wilson[1],
        per_seed_strict={r.manifest.seed: _mean(strict_units(r.records)) for r in runs},
    )


def _groups(results: Iterable[RunResult]) -> dict[tuple[str, str], list[RunResult]]:
    groups: dict[tuple[str, str], list[RunResult]] = {}
    for result in results:
        key = (result.manifest.model_id, suite_label(result.manifest))
        groups.setdefault(key, []).append(result)
    return dict(sorted(groups.items()))


def pool(results: list[RunResult]) -> list[PooledSuite]:
    """Group by (model_id, suite_label); refuse a group whose manifests differ outside
    PER_RUN_FIELDS or that repeats a seed (`IncompatibleRuns`); pool each group."""
    groups = _groups(results)
    for (model_id, label), runs in groups.items():
        _check(model_id, label, runs)
    return [_pool_group(model_id, label, runs) for (model_id, label), runs in groups.items()]


def load(paths: list[Path]) -> list[RunResult]:
    """The saved runs at `paths`, in order."""
    return [RunResult.load(path) for path in paths]
