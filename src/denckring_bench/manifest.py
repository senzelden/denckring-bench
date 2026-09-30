"""What a run leaves behind: per-instance records, the manifest, the aggregates (spec D5, D7).

The manifest carries everything a run is reproduced from — denckring's provenance, the model id,
sampling parameters, the seed, the prompt template version, the word source — plus the
wall-clock time the run started. The time lives here and never on a `Report` (D7): a verdict is
reproducible, a run is an event.

Headline `pass_at_1` and `score_at_1` are over scored (`fenced` or `bare`) instances only;
extraction failures and model errors are reported as their own rate rather than folded into the
score (spec, "Refusals and formatting are confounds"; ruling R21). `pass_at_1_strict`, which
counts every unscored instance as a failure, is published beside it so the two cannot be
confused.

`repair_at_k[k]` is the pass rate after k rounds of violations fed back (spec D5, ruling R33),
over the instances scored at round 0, so `repair_at_k[0] == pass_at_1` and the list never
decreases. `repair_at_k_strict` is the same over every instance (ruling R42), so
`repair_at_k_strict[0] == pass_at_1_strict`: an instance unscored at round 0 whose format repair
is satisfied counts there, and nowhere in `repair_at_k`.

`InstanceRecord` lives here rather than in `run.py` so the data layer does not import the loop;
`run.py` re-exports it.
"""

from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal, get_args

from denckring import Report
from denckring.core.protocol import Lang
from pydantic import BaseModel, ConfigDict, Field, model_validator

from denckring_bench.extract import Extraction, ExtractionStatus
from denckring_bench.mint import Instance
from denckring_bench.models import Completion, SamplingParams
from denckring_bench.taxonomy import UNCLASSIFIED, failure_class
from denckring_bench.tiers import Exclusion
from denckring_bench.upstream import BenchSource, UpstreamSource

#: Statuses that failed extraction. A model error (no completion at all) counts too.
_FAILED: tuple[ExtractionStatus, ...] = ("empty", "ambiguous", "refused")


class RepairAttempt(BaseModel):
    """One round of feedback and the model's revised answer (spec D5, ruling R34)."""

    model_config = ConfigDict(frozen=True)

    #: The feedback message, rendered from the previous attempt's `Report` alone.
    prompt: str
    completion: Completion | None
    error: str | None
    extraction: Extraction | None
    report: Report | None


class InstanceRecord(BaseModel):
    """One instance, everything that happened to it, and its verdict."""

    model_config = ConfigDict(frozen=True)

    instance: Instance
    #: The row's existence proof was external (spec D4), not constructed.
    row_external_proof: bool
    family: str
    prompt: str
    completion: Completion | None
    #: `ExceptionType: message` when the model call raised (ruling R22); the instance is
    #: then unscored.
    error: str | None
    extraction: Extraction | None
    #: denckring's `Report` in full; `None` unless the extraction was `fenced` or `bare`.
    report: Report | None
    #: Repair rounds, in order. A scored, unsatisfied answer gets score feedback; an `empty` or
    #: `ambiguous` one a format message (ruling R41). The chain ends at the first satisfied
    #: attempt, a `refused` one or a model error, or after the run's `repair_rounds`.
    repairs: list[RepairAttempt] = Field(default_factory=list)


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    bench_version: str
    #: `Report.provenance` less its per-check fields, identical across every scored record;
    #: `None` if nothing was scored (`run` then falls back to `provenance_of` an empty check).
    denckring_provenance: dict[str, Any] | None
    model_id: str
    sampling: SamplingParams
    #: The run id instances are minted from. A fixture run mints nothing, so there it only
    #: names the run: fixture instances do not depend on it.
    seed: int
    #: Instances minted per row; `None` for a fixture run, whose plan is every fixture
    #: instance whatever `n` is.
    n: int | None
    lang: Lang
    origin: Literal["minted", "fixture"]
    prompt_template_version: str
    #: Rounds of violation feedback allowed per instance; 0 is a single-turn run. Defaults
    #: here and on the repair aggregates are the K = 0 values, so results written before repair@k
    #: existed still load.
    repair_rounds: int = 0
    #: `prompts.FEEDBACK_TEMPLATE_VERSION`; `None` when `repair_rounds` is 0 (no feedback sent).
    feedback_template_version: str | None = None
    #: `mint.word_source(lang)`; `None` for a fixture run, which draws no words.
    word_source: str | None
    limit: int | None
    #: UTC, ISO-8601, taken when the run started.
    started_at: str
    python_version: str
    #: Set when `denckring` is not an index install (ruling R26): its direct URL and, for a
    #: local checkout, the git `HEAD` and dirty flag, since `denckring_provenance` then names a
    #: release the code is not. `None` for a released install.
    upstream_source: UpstreamSource | None
    #: This repository's own git `HEAD` and dirty flag; `None` when the bench was
    #: not run from a git checkout, and for results written before it existed.
    bench_source: BenchSource | None = None
    #: `taxonomy.taxonomy_version()`, the hash of the rule-to-class mapping the run's
    #: `failure_classes` were counted with; class counts compare only across equal versions.
    #: `None` for results written before it existed, whose `failure_classes` (absent) are
    #: recomputed on load with the loading bench's mapping.
    taxonomy_version: str | None = None


def _rate(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


class Breakdown(BaseModel):
    """Counts and rates for one slice of the records."""

    model_config = ConfigDict(frozen=True)

    instances: int
    scored: int
    pass_at_1: float | None
    score_at_1: float | None
    pass_at_1_strict: float | None

    @classmethod
    def from_records(cls, records: list[InstanceRecord]) -> "Breakdown":
        reports = [r.report for r in records if r.report is not None]
        satisfied = sum(r.satisfied for r in reports)
        return cls(
            instances=len(records),
            scored=len(reports),
            pass_at_1=_rate(satisfied, len(reports)),
            score_at_1=_rate(sum(r.score for r in reports), len(reports)),
            pass_at_1_strict=_rate(satisfied, len(records)),
        )


def _group(
    records: list[InstanceRecord], key: Callable[[InstanceRecord], str]
) -> dict[str, Breakdown]:
    groups: dict[str, list[InstanceRecord]] = {}
    for record in records:
        groups.setdefault(key(record), []).append(record)
    return {name: Breakdown.from_records(group) for name, group in sorted(groups.items())}


class Aggregates(BaseModel):
    model_config = ConfigDict(frozen=True)

    instances: int
    scored: int
    #: Every extraction status, zero included. Model errors have no extraction.
    extraction: dict[str, int]
    error: int
    #: `(empty + ambiguous + refused + error) / instances`.
    extraction_failure_rate: float | None
    #: Headline: over scored instances only.
    pass_at_1: float | None
    score_at_1: float | None
    #: Every unscored instance counted as a failure.
    pass_at_1_strict: float | None
    by_family: dict[str, Breakdown]
    #: `external` or `constructed` existence proof (spec D4).
    by_proof: dict[str, Breakdown]
    #: Completions that stopped at `max_tokens`: cut off, so a failure may be the budget's
    #: rather than the model's. Counted whatever their extraction status.
    truncated: int
    tokens_in: int
    #: As the API bills it: on current models this includes thinking tokens, not only the
    #: visible answer.
    tokens_out: int
    latency_mean_s: float | None
    #: Raw `violation.rule` strings across failed reports; not stable upstream (spec D5).
    violation_rules: dict[str, int]
    #: Failed scored reports per failure class (`taxonomy`, spec D5): a report counts once in
    #: each class any of its violations falls in, so the counts can sum past the failures. A
    #: rule the mapping lacks counts under `unmapped`; a failed report with no violations under
    #: `unclassified`. Comparable only across runs of one `Manifest.taxonomy_version`. Empty on
    #: an `Aggregates` loaded bare from before the taxonomy; `RunResult` recomputes it from its
    #: records.
    failure_classes: dict[str, int] = Field(default_factory=dict)
    #: Index k = 0..repair_rounds: the share of instances scored at round 0 that were satisfied
    #: within k repair rounds. Empty when nothing was scored at round 0. The counts, tokens and
    #: latency above are round 0's; repairs are counted below.
    repair_at_k: list[float]
    #: As `repair_at_k`, over every instance (ruling R42); `[0] == pass_at_1_strict`. Empty when
    #: there are no records.
    repair_at_k_strict: list[float]
    #: Repair attempts made, those that ended unscored (model error or failed extraction), and
    #: those that stopped at `max_tokens`.
    repairs: int = 0
    repair_unscored: int = 0
    repair_truncated: int = 0
    repair_tokens_in: int = 0
    repair_tokens_out: int = 0

    @model_validator(mode="before")
    @classmethod
    def _single_turn_repair_at_k(cls, data: Any) -> Any:
        """A result written before repair@k was a K = 0 run: its `repair_at_k` is `[pass@1]`,
        and before the strict list its `repair_at_k_strict` is `[pass@1 strict]`."""
        if isinstance(data, dict):
            for field, source in (
                ("repair_at_k", "pass_at_1"),
                ("repair_at_k_strict", "pass_at_1_strict"),
            ):
                if field not in data:
                    value = data.get(source)
                    data = {**data, field: [] if value is None else [value]}
        return data

    @classmethod
    def from_records(cls, records: list[InstanceRecord], *, repair_rounds: int = 0) -> "Aggregates":
        """Aggregate `records` of a run that allowed `repair_rounds` rounds of feedback."""
        if repair_rounds < 0:
            raise ValueError(f"repair_rounds must be at least 0, got {repair_rounds}")
        statuses = Counter(r.extraction.status for r in records if r.extraction is not None)
        errors = sum(r.error is not None for r in records)
        completions = [r.completion for r in records if r.completion is not None]
        overall = Breakdown.from_records(records)
        attempts = [a for r in records for a in r.repairs]
        repaired = [a.completion for a in attempts if a.completion is not None]
        rules = Counter(
            v.rule
            for r in records
            if r.report is not None and not r.report.satisfied
            for v in r.report.violations
        )
        return cls(
            instances=overall.instances,
            scored=overall.scored,
            extraction={s: statuses[s] for s in get_args(ExtractionStatus)},
            error=errors,
            extraction_failure_rate=_rate(sum(statuses[s] for s in _FAILED) + errors, len(records)),
            pass_at_1=overall.pass_at_1,
            score_at_1=overall.score_at_1,
            pass_at_1_strict=overall.pass_at_1_strict,
            by_family=_group(records, lambda r: r.family),
            by_proof=_group(
                records, lambda r: "external" if r.row_external_proof else "constructed"
            ),
            truncated=sum(c.stop_reason == "max_tokens" for c in completions),
            tokens_in=sum(c.input_tokens for c in completions),
            tokens_out=sum(c.output_tokens for c in completions),
            latency_mean_s=_rate(sum(c.latency_s for c in completions), len(completions)),
            violation_rules=dict(rules.most_common()),
            failure_classes=_failure_classes(records),
            repair_at_k=_repair_at_k(records, repair_rounds),
            repair_at_k_strict=_repair_at_k(records, repair_rounds, strict=True),
            repairs=len(attempts),
            repair_unscored=sum(a.report is None for a in attempts),
            repair_truncated=sum(c.stop_reason == "max_tokens" for c in repaired),
            repair_tokens_in=sum(c.input_tokens for c in repaired),
            repair_tokens_out=sum(c.output_tokens for c in repaired),
        )


def _failure_classes(records: list[InstanceRecord]) -> dict[str, int]:
    """Round-0 failed scored reports per failure class, most common first."""
    classes = Counter(
        name
        for r in records
        if r.report is not None and not r.report.satisfied
        for name in ({failure_class(v.rule) for v in r.report.violations} or {UNCLASSIFIED})
    )
    return dict(sorted(classes.items(), key=lambda item: (-item[1], item[0])))


def _rounds_to_satisfy(record: InstanceRecord) -> int | None:
    """The round (0 = the first answer) whose answer was satisfied; `None` if none was."""
    reports = [record.report, *(a.report for a in record.repairs)]
    return next((k for k, r in enumerate(reports) if r is not None and r.satisfied), None)


def _repair_at_k(
    records: list[InstanceRecord], repair_rounds: int, *, strict: bool = False
) -> list[float]:
    """Over the instances scored at round 0, or with `strict` over all of them."""
    if over := [r for r in records if len(r.repairs) > repair_rounds]:
        raise ValueError(
            f"{over[0].instance.procedure_id} has {len(over[0].repairs)} repairs, "
            f"more than the run's {repair_rounds} rounds"
        )
    denominator = records if strict else [r for r in records if r.report is not None]
    if not denominator:
        return []
    rounds = [_rounds_to_satisfy(r) for r in denominator]
    return [
        sum(n is not None and n <= k for n in rounds) / len(denominator)
        for k in range(repair_rounds + 1)
    ]


#: Provenance fields that are a property of one check, not of the run: `fold_diacritics` is the
#: policy the procedure applied (a check parameter, and `None` where the procedure compares no
#: letters), so it differs between rows of one healthy run. It stays on each record's `Report`.
PER_CHECK_PROVENANCE: tuple[str, ...] = ("fold_diacritics",)


def provenance_of(report: Report) -> dict[str, Any] | None:
    """One report's provenance without the per-check fields; `None` if it carries none."""
    if report.provenance is None:
        return None
    return report.provenance.model_dump(exclude=set(PER_CHECK_PROVENANCE))


def run_provenance(records: Iterable[InstanceRecord]) -> dict[str, Any] | None:
    """The run-level provenance every scored record shares; a mixed run is a bug and raises.

    That is `Report.provenance` without the per-check fields (`PER_CHECK_PROVENANCE`): package
    and schema versions, the pack and its data versions, and the seed. `None` if nothing was
    scored.
    """
    seen: dict[str, Any] | None = None
    first = True
    for record in records:
        if record.report is None:
            continue
        current = provenance_of(record.report)
        if first:
            seen, first = current, False
        elif current != seen:
            raise ValueError(
                f"mixed denckring provenance in one run: {seen!r} vs {current!r} "
                f"({record.instance.procedure_id})"
            )
    return seen


class RunResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _recompute_missing_aggregates(cls, data: Any) -> Any:
        """Aggregates a result predates are recomputed from its own records, not defaulted: a
        run before `repair_at_k_strict` (ruling R42) may be K > 0, so a K = 0 list would be
        wrong, and an empty `failure_classes` beside non-empty `violation_rules` would say no
        failure was classified."""
        if not isinstance(data, dict) or not isinstance(data.get("aggregates"), dict):
            return data
        missing = {"repair_at_k_strict", "failure_classes"} - set(data["aggregates"])
        if not missing:
            return data
        records = [InstanceRecord.model_validate(r) for r in data.get("records", [])]
        filled: dict[str, Any] = {}
        if "repair_at_k_strict" in missing:
            rounds = (data.get("manifest") or {}).get("repair_rounds", 0)
            filled["repair_at_k_strict"] = _repair_at_k(records, rounds, strict=True)
        if "failure_classes" in missing:
            filled["failure_classes"] = _failure_classes(records)
        return {**data, "aggregates": {**data["aggregates"], **filled}}

    manifest: Manifest
    aggregates: Aggregates
    excluded: list[Exclusion]
    records: list[InstanceRecord]

    def write(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RunResult":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
