"""The Phase 1 run loop: plan, render, complete, extract, check (spec Phase 1).

A model call that fails at the provider or in transport (an `anthropic.APIError`, or a
`ModelCallError`) is caught per instance and recorded, so one network error cannot lose a run
(ruling R22, narrowed by R54). Any other exception from a model call, like one from rendering
or checking, is a bug in this repository, upstream or the SDK's use, and ends the run: hiding it
would publish a wrong number, as 132 identical "errors" once did.

Because those exceptions (and a Ctrl-C) still end the run, each record is appended to a journal
as it lands: a JSON-lines file whose first line is the manifest as known before any model call,
then one `InstanceRecord` per line. A crash then costs the run, not the completions paid for.

An instance with a word floor (`levels`) is graded on the checker's `Report` and the bench's
`LengthVerdict` together: it passes only if both do.

With `repair_rounds` K > 0 (spec D5, rulings R30, R41, R44), a scored answer the bench failed is
followed by up to K rounds of feedback in the same conversation, each rendered from the previous
`Report` and length verdict; an `empty` or `ambiguous` answer gets a fixed format message
instead. A chain ends at the first attempt the bench passes, a `refused` one, a model error or an
answer cut off at `max_tokens` (R44), or after K rounds; the instance's record, repairs
included, is journalled once its chain is complete.

Every model call carries the instance's seed (`call_seed`), which a seeded backend (Ollama,
ruling R57) sends to the model and the others ignore; the manifest records the rule
(`CALL_SEED_RULE`) when the backend used it.
"""

import json
import platform
import random
from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import anthropic
from denckring import Report, check
from denckring.core.protocol import Lang

from denckring_bench import __version__
from denckring_bench.extract import Extraction, extract
from denckring_bench.levels import (
    WORD_FLOORS,
    LengthVerdict,
    Level,
    length_verdict,
    level_proof,
    levels_version,
    recorded_shape,
)
from denckring_bench.manifest import (
    Aggregates,
    InstanceRecord,
    Manifest,
    RepairAttempt,
    RunResult,
    passed,
    provenance_of,
    run_provenance,
)
from denckring_bench.mint import Instance, from_fixture, mint, word_source
from denckring_bench.models import Completion, Model, ModelCallError, SamplingParams, Turn
from denckring_bench.prompts import (
    FEEDBACK_LANGS,
    FEEDBACK_TEMPLATE_VERSION,
    FORMAT_REPAIR_STATUSES,
    PROMPT_TEMPLATE_VERSION,
    render_feedback,
    render_format_feedback,
    render_prompt,
)
from denckring_bench.taxonomy import taxonomy_version
from denckring_bench.tiers import Exclusion, Row
from denckring_bench.upstream import bench_source, upstream_source

__all__ = [
    "CALL_SEED_RULE",
    "InstanceRecord",
    "call_seed",
    "instance_seed",
    "plan_instances",
    "run",
    "run_instance",
]

Origin = Literal["minted", "fixture"]


def instance_seed(seed: int, index: int) -> int:
    """The seed of a run's `index`-th instance per row.

    Derived through a string-seeded generator (SHA-512, stable across processes) so that
    different run seeds never share an instance seed the way `seed + index` would.
    """
    return random.Random(f"run:{seed}:{index}").getrandbits(63)


#: How `call_seed` derives a call's seed, recorded in the manifest of a seeded run.
CALL_SEED_RULE = (
    "every call of an instance, repairs included, is seeded with instance.seed; a fixture "
    "instance (seed null) with random.Random('fixture:' + procedure_id + ':' + lang + ':' + "
    "json.dumps(params, sort_keys=True)).getrandbits(63)"
)


def call_seed(instance: Instance) -> int:
    """The sampling seed of every model call for `instance` (`CALL_SEED_RULE`).

    A minted instance's own seed; a fixture instance has none, so a stand-in is derived from
    what defines it, stable across processes (a string seed is hashed with SHA-512).
    """
    if instance.seed is not None:
        return instance.seed
    params = json.dumps(instance.params, sort_keys=True)
    return random.Random(f"fixture:{instance.procedure_id}:{instance.lang}:{params}").getrandbits(
        63
    )


def plan_instances(
    rows: list[Row], *, lang: Lang, seed: int, n: int, origin: Origin, level: Level = "easy"
) -> list[Instance]:
    """Rows in pool order, then index. A fixture plan is every fixture instance; `n` is unused,
    and so is `level`, which must be easy: a fixture instance is its golden case's own task."""
    if origin == "fixture":
        if level != "easy":
            raise ValueError(f"a fixture run is easy only, not {level!r}")
        return [i for row in rows for i in from_fixture(row.procedure_id, lang)]
    return [
        mint(row.procedure_id, lang, instance_seed(seed, index), level)
        for row in rows
        for index in range(n)
    ]


Attempt = tuple[Turn | None, str | None, Extraction | None, Report | None, LengthVerdict | None]


def _attempt(
    instance: Instance, model: Model, history: list[Turn], prompt: str, params: SamplingParams
) -> Attempt:
    """One model call on top of `history`, extracted, checked and measured against any floor."""
    turn: Turn | None = None
    error: str | None = None
    try:
        turn = model.converse(tuple(history), prompt, params=params, seed=call_seed(instance))
    except (anthropic.APIError, ModelCallError) as exc:  # rulings R22, R54: this instance's
        error = f"{type(exc).__name__}: {exc}"
    extraction = None
    report = None
    length = None
    if turn is not None:
        completion = turn.completion
        extraction = extract(completion.text, stop_reason=completion.stop_reason)
        if extraction.status in ("fenced", "bare") and extraction.text is not None:
            report = check(
                instance.procedure_id, extraction.text, lang=instance.lang, **instance.params
            )
            length = length_verdict(extraction.text, instance.word_floor, instance.lang)
    return turn, error, extraction, report, length


def _completion(turn: Turn | None) -> Completion | None:
    return None if turn is None else turn.completion


def run_instance(
    instance: Instance, row: Row, model: Model, params: SamplingParams, *, repair_rounds: int = 0
) -> InstanceRecord:
    prompt = render_prompt(instance)
    turn, error, extraction, report, length = _attempt(instance, model, [], prompt, params)
    history = [] if turn is None else [turn]
    repairs: list[RepairAttempt] = []
    last, last_length, last_extraction, last_turn = report, length, extraction, turn
    while len(repairs) < repair_rounds:
        if last is not None:
            if passed(last, last_length):
                break
            feedback = render_feedback(last, instance.lang, last_length)
        elif (
            last_extraction is not None
            and last_extraction.status in FORMAT_REPAIR_STATUSES
            and last_turn is not None
            and last_turn.completion.stop_reason != "max_tokens"  # R44: not a format fault
        ):
            feedback = render_format_feedback(last_extraction.status, instance.lang)
        else:  # refused, or the model call raised
            break
        r_turn, r_error, r_extraction, last, last_length = _attempt(
            instance, model, history, feedback, params
        )
        last_extraction, last_turn = r_extraction, r_turn
        repairs.append(
            RepairAttempt(
                prompt=feedback,
                completion=_completion(r_turn),
                error=r_error,
                extraction=r_extraction,
                report=last,
                length=last_length,
            )
        )
        if r_turn is not None:
            history.append(r_turn)
    return InstanceRecord(
        instance=instance,
        row_external_proof=row.external_proof,
        family=row.family,
        prompt=prompt,
        completion=_completion(turn),
        error=error,
        extraction=extraction,
        report=report,
        repairs=repairs,
        length=length,
        row_shape=recorded_shape(row.procedure_id),
        level_proof=level_proof(row.procedure_id, instance.level),
    )


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _fallback_provenance(plan: list[Instance]) -> dict[str, Any] | None:
    """Run-level provenance when nothing was scored (every answer errored or was refused).

    A check of the empty string on the first planned row: its provenance does not depend on the
    text, and no model answer is scored to obtain it.
    """
    if not plan:
        return None
    first = plan[0]
    report = check(first.procedure_id, "", lang=first.lang, **first.params)
    return provenance_of(report)


def run(
    rows: list[Row],
    model: Model,
    params: SamplingParams,
    *,
    lang: Lang,
    seed: int,
    n: int,
    origin: Origin,
    limit: int | None,
    excluded: list[Exclusion],
    clock: Callable[[], datetime] = _utc_now,
    journal: Path | None = None,
    repair_rounds: int = 0,
    level: Level = "easy",
) -> RunResult:
    """Run every planned instance (the first `limit`, if given) and aggregate.

    With `journal`, the partial manifest and then each record are appended to it as they land
    (an existing journal is never overwritten: it may hold paid completions, so this raises
    `FileExistsError`); on any exception the journal keeps what was done and the exception
    propagates. `repair_rounds` bounds the feedback rounds per instance (0: single-turn).
    `level` is the difficulty (`levels`); a fixture run is easy only.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    if repair_rounds < 0:
        raise ValueError(f"repair_rounds must be at least 0, got {repair_rounds}")
    if repair_rounds and lang not in FEEDBACK_LANGS:
        # Before any model call: failing at the first repair would waste the answers paid for.
        raise ValueError(f"no feedback template for language {lang!r}")
    started = clock()
    if started.tzinfo is None:
        raise ValueError("the run clock must return a timezone-aware datetime")
    by_id = {row.procedure_id: row for row in rows}
    plan = plan_instances(rows, lang=lang, seed=seed, n=n, origin=origin, level=level)
    if limit is not None:
        plan = plan[:limit]
    if not plan:
        raise ValueError("the plan is empty: no instances to run")
    # Before the first model call: if this raised after the calls, a paid run would be lost.
    fallback_provenance = _fallback_provenance(plan)
    upstream = upstream_source()
    bench = bench_source()

    def manifest(provenance: dict[str, Any] | None) -> Manifest:
        return Manifest(
            bench_version=__version__,
            denckring_provenance=provenance,
            model_id=model.id,
            backend=model.backend,
            sampling=params,
            call_seed_rule=CALL_SEED_RULE if model.backend.seeded else None,
            seed=seed,
            n=n if origin == "minted" else None,
            lang=lang,
            origin=origin,
            level=level,
            word_floor=WORD_FLOORS[level],
            levels_version=levels_version(),
            prompt_template_version=PROMPT_TEMPLATE_VERSION,
            repair_rounds=repair_rounds,
            feedback_template_version=FEEDBACK_TEMPLATE_VERSION if repair_rounds else None,
            word_source=word_source(lang, level) if origin == "minted" else None,
            limit=limit,
            started_at=started.astimezone(UTC).isoformat(),
            python_version=platform.python_version(),
            upstream_source=upstream,
            bench_source=bench,
            taxonomy_version=taxonomy_version(),
        )

    records: list[InstanceRecord] = []
    with ExitStack() as stack:
        sink = None
        if journal is not None:
            sink = stack.enter_context(journal.open("x", encoding="utf-8"))
            sink.write(manifest(fallback_provenance).model_dump_json() + "\n")
            sink.flush()
        for instance in plan:
            record = run_instance(
                instance, by_id[instance.procedure_id], model, params, repair_rounds=repair_rounds
            )
            records.append(record)
            if sink is not None:
                sink.write(record.model_dump_json() + "\n")
                sink.flush()
    return RunResult(
        manifest=manifest(run_provenance(records) or fallback_provenance),
        aggregates=Aggregates.from_records(records, repair_rounds=repair_rounds),
        excluded=excluded,
        records=records,
    )
