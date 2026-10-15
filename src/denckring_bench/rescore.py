"""Re-scoring a stored run under the installed checkers (spec D17, ruling R185).

A run carries across a `denckring` pin only if nothing it measured moved: re-minting its plan
gives the instances it answered, re-rendering gives the prompts it sent, and re-checking its
answers gives the verdicts it recorded. Anything else refuses, listing every difference; the
source file is never touched.

A replayed run (`first_answers_from`, ruling R116) is not supported: its first answers were
another run's, graded under that run's manifest, so it refuses as `RescoreUnsupported`.
"""

import hashlib
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from denckring import Report
from pydantic import BaseModel, ConfigDict

from denckring_bench.checkers import checker_versions
from denckring_bench.composition import Composite, Task
from denckring_bench.extract import extract
from denckring_bench.levels import LengthVerdict
from denckring_bench.manifest import (
    Aggregates,
    ConversationTurn,
    InstanceRecord,
    Manifest,
    RepairAttempt,
    RescoredFrom,
    RunResult,
    _answers,
    run_provenance,
)
from denckring_bench.mint import Instance
from denckring_bench.models import Turn
from denckring_bench.pooling import instance_key
from denckring_bench.prompts import FeedbackMode, render_prompt
from denckring_bench.run import (
    Attempt,
    _fallback_provenance,
    grade,
    next_prompt,
    plan_instances,
    repair_due,
    rows_for,
    suite_fields,
)
from denckring_bench.turns import is_conversation, turn_instance
from denckring_bench.upstream import bench_source, upstream_source


class Move(BaseModel):
    """One difference between the stored run and its re-check."""

    model_config = ConfigDict(frozen=True)

    #: The record (`#<index> <procedure_id>`) and the attempt (`round 0`, `repair 1`, `turn 2`).
    where: str
    field: str
    before: Any
    after: Any


class RescoreRefused(ValueError):
    """Something the run measured moved: nothing is written (ruling R185)."""

    def __init__(self, moves: list[Move]) -> None:
        super().__init__(f"{len(moves)} difference(s)")
        self.moves = moves


class RescoreUnsupported(ValueError):
    """A run shape `rescore` cannot re-render faithfully, named by its manifest field."""


#: One stored answer: a record's first, a repair, or a later turn.
_Step = InstanceRecord | RepairAttempt | ConversationTurn

#: One answer's re-check: its reports and length verdict.
_Graded = tuple[list[Report] | None, LengthVerdict | None]


def _plan(manifest: Manifest) -> Sequence[Task]:
    """The run's plan re-minted under the installed versions, cut to its limit."""
    plan = plan_instances(
        rows_for(manifest),
        lang=manifest.lang,
        seed=manifest.seed,
        n=manifest.n or 1,
        origin=manifest.origin,
        level=manifest.level,
        compose=manifest.compose or 1,
        suite=manifest.suite or "constraints",
        ladder=manifest.lipogram_ladder or "size",
    )
    return plan if manifest.limit is None else plan[: manifest.limit]


def _instance_name(instance: Instance | Composite) -> str:
    return instance.name if isinstance(instance, Composite) else instance.procedure_id


def _name(record: InstanceRecord, index: int) -> str:
    return f"#{index} {_instance_name(record.instance)}"


#: `suite_fields` keys rescore records afresh without comparing: what R183 and R184 change on
#: purpose (`word_source`'s old string form is expected to differ) and what records the
#: installation (controller ruling on R185).
_NOT_COMPARED = frozenset({"word_source", "bench_version"})


def _manifest_moves(manifest: Manifest, settings: dict[str, Any]) -> list[Move]:
    """Each suite-defining field the installed bench would record otherwise than the source
    did. `suite_fields` gives a value only where the field defines this run's suite, so a
    field the source predates (`None` against a value) is a difference; the one exception is
    `ladder`, which the manifest itself reads as `size` when unset (`lipogram_ladder`)."""
    stored = dict(manifest)
    if manifest.suite == "lipograms":
        stored["ladder"] = manifest.lipogram_ladder
    return [
        Move(where="manifest", field=key, before=stored[key], after=value)
        for key, value in settings.items()
        if key not in _NOT_COMPARED and stored[key] != value
    ]


def _instance_moves(result: RunResult, plan: Sequence[Task]) -> list[Move]:
    """The records' instances against the re-minted plan's, each planned instance once per
    sample, as a multiset of unit keys (R178): a run's order is not part of the task (R185,
    amended 2026-10-15). Each key whose count differs is a move, as is the record count."""
    k = result.manifest.samples or 1
    stored = Counter(instance_key(record.instance) for record in result.records)
    planned = Counter(instance_key(task) for task in plan for _ in range(k))
    names = {instance_key(r.instance): _instance_name(r.instance) for r in result.records}
    names.update((instance_key(task), _instance_name(task)) for task in plan)
    moves = []
    if len(result.records) != len(plan) * k:
        moves.append(
            Move(where="run", field="instance", before=len(result.records), after=len(plan) * k)
        )
    for key in sorted(stored.keys() | planned.keys()):
        if stored[key] != planned[key]:
            where = f"instance {key} {names[key]}"
            moves.append(
                Move(where=where, field="instance", before=stored[key], after=planned[key])
            )
    return moves


def _stored_reports(step: _Step) -> list[Report] | None:
    if isinstance(step, ConversationTurn):
        return None if step.report is None else [step.report]
    return step.reports


def _verdict_moves(where: str, step: _Step, graded: _Graded) -> list[Move]:
    """Satisfied, score and rule set per report, and the length verdict, before and after."""
    before, after = _stored_reports(step), graded[0]
    moves = []
    if before is None or after is None or len(before) != len(after):
        if before != after:
            count = (None if before is None else len(before), None if after is None else len(after))
            moves.append(Move(where=where, field="reports", before=count[0], after=count[1]))
    else:
        for part, (old, new) in enumerate(zip(before, after, strict=True)):
            at = where if len(before) == 1 else f"{where} component {part}"
            old_rules = sorted({v.rule for v in old.violations})
            new_rules = sorted({v.rule for v in new.violations})
            for field, a, b in (
                ("satisfied", old.satisfied, new.satisfied),
                ("score", old.score, new.score),
                ("rules", old_rules, new_rules),
            ):
                if a != b:
                    moves.append(Move(where=at, field=field, before=a, after=b))
    old_met = None if step.length is None else step.length.met
    new_met = None if graded[1] is None else graded[1].met
    if old_met != new_met:
        moves.append(Move(where=where, field="length", before=old_met, after=new_met))
    return moves


def _regrade(where: str, task: Task, step: _Step, moves: list[Move]) -> _Graded:
    """`step`'s answer extracted and checked again, its differences appended to `moves`."""
    completion, extraction = step.completion, step.extraction
    if completion is not None:
        fresh = extract(completion.text, stop_reason=completion.stop_reason)
        if fresh != extraction:
            before = None if extraction is None else extraction.model_dump(mode="json")
            after = fresh.model_dump(mode="json")
            moves.append(Move(where=where, field="extraction", before=before, after=after))
    graded: _Graded = (None, None)
    if extraction is not None and extraction.status in ("fenced", "bare"):
        assert extraction.text is not None  # a fenced or bare extraction's
        graded = grade(task, extraction.text)
    moves += _verdict_moves(where, step, graded)
    return graded


def _prompt_move(where: str, stored: str, expected: str | None) -> list[Move]:
    if stored == expected:
        return []
    return [Move(where=where, field="prompt", before=stored, after=expected)]


def _as_attempt(step: _Step, graded: _Graded) -> Attempt:
    """A stored answer as `run`'s `Attempt`, its reports the re-checked ones."""
    turn = None if step.completion is None else Turn(step.prompt, step.completion)
    return turn, step.error, step.extraction, graded[0], graded[1]


def _chain_steps(
    where: str, task: Task, record: InstanceRecord, mode: FeedbackMode, moves: list[Move]
) -> list[_Graded]:
    """A record's first answer and its repairs: each repair's prompt rendered from the
    re-checked attempt before it, as `run`'s chain renders it."""
    moves += _prompt_move(f"{where} round 0", record.prompt, render_prompt(task))
    previous: _Step = record
    graded = [_regrade(f"{where} round 0", task, record, moves)]
    for number, repair in enumerate(record.repairs, start=1):
        at = f"{where} repair {number}"
        attempt = _as_attempt(previous, graded[-1])
        expected = next_prompt(task, attempt, mode) if repair_due(attempt) else None
        moves += _prompt_move(at, repair.prompt, expected)
        graded.append(_regrade(at, task, repair, moves))
        previous = repair
    return graded


def _turn_steps(
    where: str, conversation: Instance, record: InstanceRecord, moves: list[Move]
) -> list[_Graded]:
    """A conversation's turns, each prompted and graded as its own turn instance."""
    steps: list[_Step] = [record, *(record.later_turns or [])]
    graded = []
    for number, step in enumerate(steps, start=1):
        at = f"{where} round 0" if number == 1 else f"{where} turn {number}"
        task = turn_instance(conversation, number)
        moves += _prompt_move(at, step.prompt, render_prompt(task))
        graded.append(_regrade(at, task, step, moves))
    return graded


def _stored(task: Task, graded: _Graded) -> dict[str, Any]:
    reports, length = graded
    if reports is None:
        return {"report": None, "component_reports": None, "length": length}
    if isinstance(task, Composite):
        return {"report": None, "component_reports": reports, "length": length}
    return {"report": reports[0], "component_reports": None, "length": length}


def _rebuilt(record: InstanceRecord, graded: list[_Graded], external: bool) -> InstanceRecord:
    """`record` with its re-checked reports and the installed pool's proof flag."""
    task = record.instance
    update: dict[str, Any] = {**_stored(task, graded[0]), "row_external_proof": external}
    if record.later_turns is not None:
        update["later_turns"] = [
            turn.model_copy(update={"report": g[0][0] if g[0] else None, "length": g[1]})
            for turn, g in zip(record.later_turns, graded[1:], strict=True)
        ]
    else:
        update["repairs"] = [
            repair.model_copy(update=_stored(task, g))
            for repair, g in zip(record.repairs, graded[1:], strict=True)
        ]
    return record.model_copy(update=update)


def rescore(result: RunResult, source: Path) -> RunResult:
    """`result`, read from `source`, re-checked under the installed versions; raises
    `RescoreRefused` listing every move, or `RescoreUnsupported`, and writes nothing."""
    m = result.manifest
    if m.first_answers_from is not None:
        raise RescoreUnsupported(
            "first_answers_from: a replayed run's first answers are another run's; rescore that "
            "run, not this one (not supported)"
        )
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    rows = {row.procedure_id: row for row in rows_for(m)}
    plan = _plan(m)
    settings = suite_fields(
        suite=m.suite or "constraints",
        lang=m.lang,
        level=m.level,
        ladder=m.lipogram_ladder or "size",
        compose=m.compose or 1,
        repair_rounds=m.repair_rounds,
        feedback=m.feedback,
        origin=m.origin,
    )
    moves = _manifest_moves(m, settings) + _instance_moves(result, plan)
    records = []
    for index, record in enumerate(result.records):
        where, task = _name(record, index), record.instance
        if isinstance(task, Instance) and is_conversation(task):
            graded = _turn_steps(where, task, record, moves)
        else:
            graded = _chain_steps(where, task, record, m.feedback, moves)
        row = None if isinstance(task, Composite) else rows.get(task.procedure_id)
        external = record.row_external_proof if row is None else row.external_proof
        records.append(_rebuilt(record, graded, external))
    if moves:
        raise RescoreRefused(moves)
    manifest = Manifest.model_validate(
        {
            **dict(m),
            **settings,
            "denckring_provenance": run_provenance(_answers(records)) or _fallback_provenance(plan),
            "checker_versions": checker_versions(plan),
            "upstream_source": upstream_source(),
            "bench_source": bench_source(),
            "rescored_from": RescoredFrom(name=source.name, sha256=digest),
        }
    )
    return RunResult(
        manifest=manifest,
        aggregates=Aggregates.from_records(records, repair_rounds=m.repair_rounds),
        excluded=result.excluded,
        records=records,
    )
