"""The Phase 1 run loop: plan, render, complete, extract, check (spec Phase 1).

A model call that fails at the provider or in transport (an `anthropic.APIError`, or a
`ModelCallError`) is caught per instance and recorded, so one network error cannot lose a run
(ruling R22, narrowed by R54). Any other exception from a model call, like one from rendering
or checking, is a bug in this repository, upstream or the SDK's use, and ends the run: hiding it
would publish a wrong number, as 132 identical "errors" once did.

Because those exceptions (and a Ctrl-C) still end the run, each record is appended to a journal
as it lands: a JSON-lines file whose first line is the manifest as known before any model call,
then one `InstanceRecord` per line. A crash then costs the run, not the completions paid for.

An instance with a word floor (`levels`; a lipogram's is its suite's, `manifest.floor_of`) is
graded on the checker's `Report` and the bench's `LengthVerdict` together: it passes only if both
do.

With `repair_rounds` K > 0 (spec D5, rulings R30, R41, R44), a scored answer the bench failed is
followed by up to K rounds of feedback in the same conversation, each rendered from the previous
`Report` and length verdict; an `empty` or `ambiguous` answer gets a fixed format message
instead. A chain ends at the first attempt the bench passes, a `refused` one, a model error or an
answer cut off at `max_tokens` (R44), or after K rounds; the instance's record, repairs
included, is journalled once its chain is complete. The `feedback` mode (spec D11 §4) sets how
much score feedback tells: `located` (the default), `count` or `blind`; format messages are the
same in every mode.

A turns conversation (spec D11 §5) is one chain of its own: each turn's prompt after the
earlier turns and answers, through each model's turn objects as a repair chain is (ruling R32),
every turn asked whatever the earlier ones scored; only a failed call, which leaves no answer to
continue from, ends it (ruling R120). Its record holds every turn (`InstanceRecord.later_turns`).
The suite has no repair rounds (ruling R119).

Every model call carries the instance's seed (`call_seed`), which a seeded backend (Ollama,
ruling R57) sends to the model and the others ignore; the manifest records the rule
(`CALL_SEED_RULE`) when the backend used it.

With `samples` K > 1 (spec D16, ruling R180) every planned instance is asked K times, its samples
adjacent in plan order; each sample is its own chain (its own repairs, or its own conversation),
seeded with the instance's call seed mixed with the sample's index (`call_seed`), and its record
carries `sample`. Sample 0 keeps the K = 1 seed, and a K = 1 run is the run it always was.
"""

import json
import platform
import random
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, overload

import anthropic
from denckring import Lang, Report, check

from denckring_bench import __version__
from denckring_bench.api import INT32_SEED_BACKENDS, INT32_SEED_RULE
from denckring_bench.chronograms import PROCEDURE_ID as CHRONOGRAM_ID
from denckring_bench.chronograms import RUNGS, chronogram_rows, mint_chronogram
from denckring_bench.chronograms import constants as chronogram_constants
from denckring_bench.chronograms import word_source as chronogram_word_source
from denckring_bench.composition import (
    COMPOSE_SIZES,
    Composite,
    Task,
    composition_version,
    mint_composite,
)
from denckring_bench.extract import Extraction, extract
from denckring_bench.letters import letter_frequencies_version
from denckring_bench.levels import (
    WORD_FLOORS,
    LengthVerdict,
    Level,
    Proof,
    Shape,
    length_verdict,
    level_proof,
    levels_version,
    recorded_shape,
)
from denckring_bench.limits import check_limit, check_plan
from denckring_bench.lipograms import (
    LENGTHS,
    LIPOGRAM_WORDS,
    SIZES,
    ladder_constants,
    lipogram_rows,
    mint_length_lipogram,
    mint_lipogram,
)
from denckring_bench.lipograms import PROCEDURE_ID as LIPOGRAM_ID
from denckring_bench.lipograms import word_source as lipogram_word_source
from denckring_bench.manifest import (
    Aggregates,
    ConversationTurn,
    FirstAnswers,
    InstanceRecord,
    Manifest,
    RepairAttempt,
    RunResult,
    _answers,
    ceiling_of,
    floor_of,
    passed,
    provenance_of,
    records_digest,
    run_provenance,
)
from denckring_bench.mint import Instance, from_fixture, mint, mintable_pool, word_source
from denckring_bench.models import (
    API_BACKENDS,
    Backend,
    Completion,
    Model,
    ModelCallError,
    SamplingParams,
    Turn,
    placeholder_turn,
    replay_turn,
)
from denckring_bench.positions import KINDS as POSITION_KINDS
from denckring_bench.positions import LENGTHS as POSITION_LENGTHS
from denckring_bench.positions import constants as positions_constants
from denckring_bench.positions import mint_positions, positions_rows
from denckring_bench.positions import word_source as positions_word_source
from denckring_bench.prompts import (
    CHRONOGRAM_TEMPLATE_VERSIONS,
    COMPOSITE_TEMPLATE_VERSION,
    FEEDBACK_LANGS,
    FEEDBACK_MODE_TEMPLATE_VERSIONS,
    FEEDBACK_MODES,
    FEEDBACK_TEMPLATE_VERSIONS,
    FORMAT_REPAIR_STATUSES,
    LIPOGRAM_LENGTH_TEMPLATE_VERSIONS,
    LIPOGRAM_TEMPLATE_VERSIONS,
    POSITIONS_TEMPLATE_VERSION,
    PROMPT_TEMPLATE_VERSIONS,
    TRANSFORM_TEMPLATE_VERSION,
    TURNS_TEMPLATE_VERSION,
    VIGILANCE_TEMPLATE_VERSIONS,
    FeedbackMode,
    render_composite_feedback,
    render_feedback,
    render_format_feedback,
    render_prompt,
    render_transform_feedback,
    turn_placeholder,
    version_in,
)
from denckring_bench.reasoning import level_of
from denckring_bench.taxonomy import taxonomy_version
from denckring_bench.templates import SUITES, Ladder, Suite
from denckring_bench.tiers import Exclusion, Row
from denckring_bench.transforms import mint_transform, transform_rows
from denckring_bench.transforms import word_source as transform_word_source
from denckring_bench.turns import PROCEDURE_ID as TURNS_ID
from denckring_bench.turns import constants as turns_constants
from denckring_bench.turns import (
    is_conversation,
    mint_control,
    mint_conversation,
    turn_instance,
    turns_rows,
)
from denckring_bench.turns import word_source as turns_word_source
from denckring_bench.upstream import bench_source, upstream_source
from denckring_bench.vigilance import ROWS as VIGILANCE_ROWS
from denckring_bench.vigilance import VIGILANCE_WORDS, mint_vigilance, vigilance_rows
from denckring_bench.vigilance import constants as vigilance_constants
from denckring_bench.vigilance import word_source as vigilance_word_source

__all__ = [
    "CALL_SEED_RULE",
    "CALL_SEED_RULE_SAMPLED",
    "InstanceRecord",
    "grade",
    "next_prompt",
    "repair_due",
    "rows_for",
    "select_rows",
    "call_seed",
    "call_seed_rule",
    "instance_seed",
    "plan_instances",
    "run",
    "composite_seed",
    "run_composite",
    "run_conversation",
    "run_instance",
    "run_task",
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


#: `CALL_SEED_RULE` as a run with `--samples` K > 1 records it (R180); a K = 1 run records
#: `CALL_SEED_RULE`, unchanged.
CALL_SEED_RULE_SAMPLED = (
    CALL_SEED_RULE + "; with --samples K, sample s > 0 of an instance is seeded with "
    "random.Random('sample:' + the call seed above + ':' + s).getrandbits(63)"
)


def call_seed_rule(backend: Backend, samples: int = 1) -> str | None:
    """The call-seed rule a run on `backend` records: `None` when the backend sends no seed,
    else `CALL_SEED_RULE` (`CALL_SEED_RULE_SAMPLED` with `samples` K > 1, R180), with the
    reduction a 32-bit seed field takes (`api.INT32_SEED_RULE`) appended on Gemini and Mistral
    (final review)."""
    if not backend.seeded:
        return None
    rule = CALL_SEED_RULE if samples == 1 else CALL_SEED_RULE_SAMPLED
    return rule + (INT32_SEED_RULE if backend.name in INT32_SEED_BACKENDS else "")


def call_seed(instance: Instance | Composite, sample: int = 0) -> int:
    """The sampling seed of every model call for `instance`'s sample `sample`
    (`CALL_SEED_RULE`, `CALL_SEED_RULE_SAMPLED`).

    A minted instance's or a composite's own seed (`instance.seed` in the record either way); a
    fixture instance has none, so a stand-in is derived from what defines it, stable across
    processes (a string seed is hashed with SHA-512). Sample 0 is that seed; sample s > 0 mixes
    it with s (R180), before any reduction a backend applies when it sends it.
    """
    if instance.seed is not None:
        base = instance.seed
    else:
        params = json.dumps(instance.params, sort_keys=True)
        base = random.Random(
            f"fixture:{instance.procedure_id}:{instance.lang}:{params}"
        ).getrandbits(63)
    if sample == 0:
        return base
    return random.Random(f"sample:{base}:{sample}").getrandbits(63)


def composite_seed(seed: int, k: int, index: int) -> int:
    """The seed of a `--compose k` run's `index`-th composite (spec D8, ruling R67).

    Derived as `instance_seed` is, from `"composite:{seed}:{k}:{index}"`, so a run's
    composites, its k = 2 and k = 3 composites and its single-row instances never share one;
    `composition.mint_composite` derives every draw and component seed from it.
    """
    return random.Random(f"composite:{seed}:{k}:{index}").getrandbits(63)


#: The suites each language the bench has prompts for has templates for (spec D18, R195):
#: `run` refuses any other before any call. `tests/test_german_runs.py` holds the table to the
#: rows `select_rows` finds.
TEMPLATE_SUITES: dict[Lang, frozenset[Suite]] = {
    "en": frozenset(SUITES),
    "de": frozenset({"constraints", "lipograms", "chronogram", "vigilance"}),
}

#: The languages whose composites have templates (`--compose` 2 or 3, spec D8).
COMPOSE_LANGS: frozenset[Lang] = frozenset({"en"})

#: Each language's name in a refusal.
LANGUAGE_NAMES: dict[Lang, str] = {"en": "English", "de": "German"}


def language_refusal(suite: Suite, lang: Lang, compose: int) -> str | None:
    """Why `run` refuses `suite`, `compose` rows at a time, in `lang`, or `None` (R195)."""
    name = LANGUAGE_NAMES[lang]
    if suite not in TEMPLATE_SUITES[lang]:
        return f"no {name} templates for {suite}"
    if compose != 1 and lang not in COMPOSE_LANGS:
        return f"no {name} templates for composition"
    return None


def select_rows(
    suite: Suite, lang: Lang, ladder: Ladder, level: Level = "easy"
) -> tuple[list[Row], list[Exclusion]]:
    """The rows a run of `suite` in `lang` (on `ladder`, for lipograms) plans from, and the
    pool's exclusions: `run_command` selects with it, and `rows_for` re-selects a stored run's
    with the same code (ruling R185). The constraints pool at a harder `level` leaves out the
    rows whose setting there is not shown in `lang` (`levels.level_unproven`, spec D18)."""
    if suite == "transforms":
        return transform_rows(lang)
    if suite == "lipograms":
        return lipogram_rows(lang, ladder)
    if suite == "chronogram":
        return chronogram_rows(lang)
    if suite == "vigilance":
        return vigilance_rows(lang)
    if suite == "turns":
        return turns_rows(lang)
    if suite == "positions":
        return positions_rows(lang)
    return mintable_pool(lang, level)


def rows_for(manifest: Manifest) -> list[Row]:
    """The rows `run_command` selects for the run `manifest` records: its suite, language and
    ladder and level (`select_rows`); its level and `compose` choose from these rows in
    `plan_instances`."""
    suite: Suite = manifest.suite or "constraints"
    return select_rows(suite, manifest.lang, manifest.lipogram_ladder or "size", manifest.level)[0]


@overload
def plan_instances(
    rows: list[Row],
    *,
    lang: Lang,
    seed: int,
    n: int,
    origin: Origin,
    level: Level = "easy",
    compose: Literal[1] = 1,
    suite: Suite = "constraints",
    ladder: Ladder = "size",
) -> list[Instance]: ...


@overload
def plan_instances(
    rows: list[Row],
    *,
    lang: Lang,
    seed: int,
    n: int,
    origin: Origin,
    level: Level = "easy",
    compose: int,
    suite: Suite = "constraints",
    ladder: Ladder = "size",
) -> Sequence[Task]: ...


def plan_instances(
    rows: list[Row],
    *,
    lang: Lang,
    seed: int,
    n: int,
    origin: Origin,
    level: Level = "easy",
    compose: int = 1,
    suite: Suite = "constraints",
    ladder: Ladder = "size",
) -> Sequence[Task]:
    """Rows in pool order, then index. A fixture plan is every fixture instance; `n` is unused,
    and so is `level`, which must be easy: a fixture instance is its golden case's own task.

    With `compose` k > 1, `len(rows) * n` composites of k rows drawn from `rows` (spec D8: as
    many as a single run at that `n`), the i-th from `composite_seed(seed, k, i)`; at k = 1 the
    plan is the single-row one, unchanged.

    With `suite="transforms"` (spec D9), `rows` are transform rows and each instance is minted
    by `transforms.mint_transform` from the same instance seeds; transforms are minted, never
    from fixtures, and never composed.

    With `suite="lipograms"` (spec D10), `rows` is the suite's one row (`lipograms.
    lipogram_rows`) and the plan is `n` instances per rung, rungs in `lipograms.SIZES` order,
    each by `lipograms.mint_lipogram` from the same instance seeds; lipograms are minted, easy
    and never composed. With `ladder="length"` (spec D11 §1) the plan is, for each of `n`
    instance seeds in turn, every rung in `lipograms.LENGTHS` order, each by `lipograms.
    mint_length_lipogram`: one seed forbids the same set at every rung (ruling R95), and its
    rungs are adjacent, so a `limit` keeps them whole (ruling R134).

    With `suite="chronogram"` (spec D11 §2), `rows` is the suite's one row (`chronograms.
    chronogram_rows`) and the plan is, for each of `n` instance seeds in turn, every rung in
    `chronograms.RUNGS` order, each by `chronograms.mint_chronogram`: one seed asks for the same
    year at every rung, and its rungs are adjacent, so a `limit` keeps them whole (ruling R134).
    Chronograms are minted, easy and never composed.

    With `suite="vigilance"` (spec D11 §3), `rows` are the suite's rows (`vigilance.
    vigilance_rows`) and the plan is `n` instances per row, rows in order, each by
    `vigilance.mint_vigilance` from the same instance seeds; minted, easy and never composed.

    With `suite="turns"` (spec D11 §5), `rows` is the suite's one row (`turns.turns_rows`) and
    the plan is, for each of `n` instance seeds in turn, its conversation (`turns.
    mint_conversation`) then its control (`turns.mint_control`), so a `limit` keeps the pairs
    whole (rulings R118, R124); minted, easy and never composed.

    A `limit` on a paired plan must keep its groups whole (`limits.check_limit`).

    With `suite="positions"` (spec D11 §6), `rows` are the suite's kinds (`positions.
    positions_rows`) and the plan is, for each of `n` instance seeds in turn, each target length
    in `positions.LENGTHS` order, each kind: the two kinds of one seed and length (one target,
    ruling R132) are adjacent, so a `limit` keeps the pairs whole (ruling R133); each by
    `positions.mint_positions`; minted, easy and never composed.
    """
    if compose != 1 and compose not in COMPOSE_SIZES:
        raise ValueError(f"compose must be 1 or one of {COMPOSE_SIZES}, not {compose}")
    if ladder != "size" and suite != "lipograms":
        raise ValueError(f"only the lipogram suite has a {ladder} ladder")
    if suite == "lipograms":
        if origin != "minted" or compose != 1 or level != "easy":
            raise ValueError("lipograms are minted, easy and not composed (spec D10)")
        if stray := sorted({row.procedure_id for row in rows} - {LIPOGRAM_ID}):
            raise ValueError(f"the lipogram suite has one row, {LIPOGRAM_ID}, not {stray}")
        if not rows:
            return []
        if ladder == "length":
            return [
                mint_length_lipogram(words, lang, instance_seed(seed, index))
                for index in range(n)
                for words in LENGTHS
            ]
        return [
            mint_lipogram(size, lang, instance_seed(seed, index))
            for size in SIZES
            for index in range(n)
        ]
    if suite == "chronogram":
        if origin != "minted" or compose != 1 or level != "easy":
            raise ValueError("chronograms are minted, easy and not composed (spec D11 §2)")
        if stray := sorted({row.procedure_id for row in rows} - {CHRONOGRAM_ID}):
            raise ValueError(f"the chronogram suite has one row, {CHRONOGRAM_ID}, not {stray}")
        if not rows:
            return []
        return [
            mint_chronogram(words, lang, instance_seed(seed, index))
            for index in range(n)
            for words in RUNGS
        ]
    if suite == "vigilance":
        if origin != "minted" or compose != 1 or level != "easy":
            raise ValueError("vigilance rows are minted, easy and not composed (spec D11 §3)")
        if stray := sorted({row.procedure_id for row in rows} - set(VIGILANCE_ROWS)):
            raise ValueError(f"the vigilance suite's rows are {VIGILANCE_ROWS}, not {stray}")
        return [
            mint_vigilance(row.procedure_id, lang, instance_seed(seed, index))
            for row in rows
            for index in range(n)
        ]
    if suite == "turns":
        if origin != "minted" or compose != 1 or level != "easy":
            raise ValueError("turns are minted, easy and not composed (spec D11 §5)")
        if stray := sorted({row.procedure_id for row in rows} - {TURNS_ID}):
            raise ValueError(f"the turns suite has one row, {TURNS_ID}, not {stray}")
        if not rows:
            return []
        return [
            mint(lang, instance_seed(seed, index))
            for index in range(n)
            for mint in (mint_conversation, mint_control)
        ]
    if suite == "positions":
        if origin != "minted" or compose != 1 or level != "easy":
            raise ValueError("positions are minted, easy and not composed (spec D11 §6)")
        if stray := sorted({row.procedure_id for row in rows} - set(POSITION_KINDS)):
            raise ValueError(f"the positions suite's kinds are {POSITION_KINDS}, not {stray}")
        return [
            mint_positions(row.procedure_id, length, lang, instance_seed(seed, index))
            for index in range(n)
            for length in POSITION_LENGTHS
            for row in rows
        ]
    if suite == "transforms":
        if origin != "minted" or compose != 1:
            raise ValueError("transforms are minted and not composed (spec D9)")
        return [
            mint_transform(row.procedure_id, lang, instance_seed(seed, index), level)
            for row in rows
            for index in range(n)
        ]
    if origin == "fixture":
        if level != "easy":
            raise ValueError(f"a fixture run is easy only, not {level!r}")
        if compose != 1:
            raise ValueError("a fixture run does not compose: fixtures are single rows")
        return [i for row in rows for i in from_fixture(row.procedure_id, lang)]
    if compose != 1:
        ids = {row.procedure_id for row in rows}
        return [
            mint_composite(compose, lang, composite_seed(seed, compose, index), level, rows=ids)
            for index in range(len(rows) * n)
        ]
    return [
        mint(row.procedure_id, lang, instance_seed(seed, index), level)
        for row in rows
        for index in range(n)
    ]


Attempt = tuple[
    Turn | None, str | None, Extraction | None, list[Report] | None, LengthVerdict | None
]


def task_parts(task: Task) -> list[Instance]:
    """The instances `grade` checks, in order: the task itself, or a composite's components."""
    return list(task.components) if isinstance(task, Composite) else [task]


def grade(task: Task, text: str) -> tuple[list[Report], LengthVerdict | None]:
    """`text` checked by the row's checker, or by every component's in component order, and
    measured against the task's floor."""
    parts = task_parts(task)
    reports = [check(p.procedure_id, text, lang=p.lang, **p.params) for p in parts]
    return reports, length_verdict(text, floor_of(task), task.lang, ceiling_of(task))


def _attempt(
    task: Task,
    model: Model,
    history: list[Turn],
    prompt: str,
    params: SamplingParams,
    sample: int | None = None,
) -> Attempt:
    """One model call on top of `history`, extracted, checked and measured against any floor;
    seeded for `sample` (`None`: a run of one sample)."""
    turn: Turn | None = None
    error: str | None = None
    seed = call_seed(task, sample or 0)
    try:
        turn = model.converse(tuple(history), prompt, params=params, seed=seed)
    except (anthropic.APIError, ModelCallError) as exc:  # rulings R22, R54: this instance's
        error = f"{type(exc).__name__}: {exc}"
    return _graded_attempt(task, turn, error)


def _replayed(task: Task, model: Model, prompt: str, source: InstanceRecord) -> Attempt:
    """A saved first answer as this run's round 0 (ruling R116): no call; its completion as the
    source recorded it, extracted and graded afresh, as a turn `model`'s backend can continue.

    On an API backend (`models.API_BACKENDS`), where a replayed answer is its text alone, one
    with no text (or a refusal) goes back as `prompts.TURN_PLACEHOLDER`, as a turns
    conversation sends it (ruling R125), so its format repair is a request the provider takes
    (ruling R135). The record keeps the
    saved completion; Ollama's replay stays faithful, as its live chain is."""
    if source.completion is None:
        return None, source.error, None, None, None
    turn = replay_turn(model.backend, prompt, source.completion)
    if model.backend.name in API_BACKENDS and _needs_placeholder(turn):
        turn = placeholder_turn(model.backend, turn, turn_placeholder(task.lang))
    return _graded_attempt(task, turn, None)


def _graded_attempt(task: Task, turn: Turn | None, error: str | None) -> Attempt:
    """An answer (or a failed call) extracted, checked and measured against any floor."""
    extraction = None
    reports = None
    length = None
    if turn is not None:
        completion = turn.completion
        extraction = extract(completion.text, stop_reason=completion.stop_reason)
        if extraction.status in ("fenced", "bare") and extraction.text is not None:
            reports, length = grade(task, extraction.text)
    return turn, error, extraction, reports, length


def _completion(turn: Turn | None) -> Completion | None:
    return None if turn is None else turn.completion


def _feedback(
    task: Task,
    reports: list[Report],
    length: LengthVerdict | None,
    mode: FeedbackMode = "located",
) -> str:
    """The repair prompt for an answer the checkers failed, in feedback `mode` (spec D11 §4)."""
    if isinstance(task, Composite):
        return render_composite_feedback(reports, task.lang, length, mode)
    if task.suite == "transforms":
        return render_transform_feedback(reports[0], task.lang, mode)  # ruling R73
    return render_feedback(reports[0], task.lang, length, mode)


#: An answer's checker reports as a record stores them: `(report, component_reports)`.
_Stored = tuple[Report | None, list[Report] | None]


def _stored(task: Task, reports: list[Report] | None) -> _Stored:
    if reports is None:
        return None, None
    return (None, reports) if isinstance(task, Composite) else (reports[0], None)


def repair_due(attempt: Attempt) -> bool:
    """Whether a repair round follows `attempt` (spec D5): a scored answer the bench failed, or
    an `empty` or `ambiguous` one not cut off at `max_tokens` (R44); not a passed answer, a
    `refused` one or a failed call."""
    turn, _, extraction, reports, length = attempt
    if reports is not None:
        return not passed(reports, length)
    return (
        extraction is not None
        and extraction.status in FORMAT_REPAIR_STATUSES
        and turn is not None
        and turn.completion.stop_reason != "max_tokens"  # R44: not a format fault
    )


def next_prompt(task: Task, attempt: Attempt, mode: FeedbackMode) -> str:
    """The prompt `_chain` sends after `attempt` when a repair is due (`repair_due`): score
    feedback in `mode` for a scored answer, the format message for an unextracted one."""
    _, _, extraction, reports, length = attempt
    if reports is not None:
        return _feedback(task, reports, length, mode)
    if extraction is None:
        raise ValueError("no repair follows a failed call")
    return render_format_feedback(extraction.status, task.lang)


Chain = tuple[str, Attempt, list[RepairAttempt]]


def _chain(
    task: Task,
    model: Model,
    params: SamplingParams,
    repair_rounds: int,
    feedback_mode: FeedbackMode = "located",
    source: InstanceRecord | None = None,
    sample: int | None = None,
) -> Chain:
    """The first prompt, its attempt, and the repair rounds that followed (spec D5), their
    score feedback in `feedback_mode` (spec D11 §4), every call seeded for `sample` (R180).
    With `source`, the first attempt is its saved answer, replayed (ruling R116)."""
    prompt = render_prompt(task)
    if source is None:
        first = _attempt(task, model, [], prompt, params, sample)
    else:
        first = _replayed(task, model, prompt, source)
    turn = first[0]
    history = [] if turn is None else [turn]
    repairs: list[RepairAttempt] = []
    last = first
    while len(repairs) < repair_rounds:
        if not repair_due(last):  # passed, refused, or the model call raised
            break
        feedback = next_prompt(task, last, feedback_mode)
        last = _attempt(task, model, history, feedback, params, sample)
        r_turn, r_error, r_extraction, r_reports, last_length = last
        report, parts = _stored(task, r_reports)
        repairs.append(
            RepairAttempt(
                prompt=feedback,
                completion=_completion(r_turn),
                error=r_error,
                extraction=r_extraction,
                report=report,
                length=last_length,
                component_reports=parts,
            )
        )
        if r_turn is not None:
            history.append(r_turn)
    return prompt, first, repairs


def run_instance(
    instance: Instance,
    row: Row,
    model: Model,
    params: SamplingParams,
    *,
    repair_rounds: int = 0,
    feedback: FeedbackMode = "located",
    source: InstanceRecord | None = None,
    sample: int | None = None,
) -> InstanceRecord:
    prompt, (turn, error, extraction, reports, length), repairs = _chain(
        instance, model, params, repair_rounds, feedback, source, sample
    )
    shape, proof = _shape_and_proof(instance)
    return InstanceRecord(
        instance=instance,
        row_external_proof=row.external_proof,
        family=row.family,
        prompt=prompt,
        completion=_completion(turn),
        error=error,
        extraction=extraction,
        report=_stored(instance, reports)[0],
        repairs=repairs,
        length=length,
        row_shape=shape,
        level_proof=proof,
        sample=sample,
    )


def run_conversation(
    conversation: Instance,
    row: Row,
    model: Model,
    params: SamplingParams,
    sample: int | None = None,
) -> InstanceRecord:
    """A turns conversation's record (spec D11 §5): every turn asked in one conversation, each
    graded on its own text with its cumulative set and window (`turns.turn_instance`); a failed
    call ends it, since its turn left no answer to continue from (ruling R120). With `sample`,
    one sample of it, a conversation of its own (R180)."""
    assert conversation.turns is not None  # a conversation's
    history: list[Turn] = []
    answers: list[tuple[str, Attempt]] = []
    placeholders: list[int] = []
    for number in range(1, conversation.turns + 1):
        task = turn_instance(conversation, number)
        prompt = render_prompt(task)
        if history and _needs_placeholder(history[-1]):
            # Ruling R125: a refused or empty answer goes back as a fixed text.
            placeholders.append(number - 1)
            text = turn_placeholder(conversation.lang)
            history[-1] = placeholder_turn(model.backend, history[-1], text)
        attempt = _attempt(task, model, history, prompt, params, sample)
        answers.append((prompt, attempt))
        turn = attempt[0]
        if turn is None:
            break
        history.append(turn)
    later = [
        ConversationTurn(
            prompt=prompt,
            completion=_completion(turn),
            error=error,
            extraction=extraction,
            report=_stored(conversation, reports)[0],
            length=length,
        )
        for prompt, (turn, error, extraction, reports, length) in answers[1:]
    ]
    prompt, (turn, error, extraction, reports, length) = answers[0]
    return InstanceRecord(
        instance=conversation,
        row_external_proof=row.external_proof,
        family=row.family,
        prompt=prompt,
        completion=_completion(turn),
        error=error,
        extraction=extraction,
        report=_stored(conversation, reports)[0],
        length=length,
        row_shape="open",
        level_proof=None,
        later_turns=later,
        placeholder_turns=placeholders or None,
        sample=sample,
    )


def _needs_placeholder(turn: Turn) -> bool:
    """An answer the next request cannot send back as it came (ruling R125): a refusal, or one
    with no text."""
    completion = turn.completion
    return completion.stop_reason == "refusal" or not completion.text.strip()


def _shape_and_proof(instance: Instance) -> tuple[Shape | None, Proof | None]:
    """A single-row record's shape and level proof. A transform's length is its rule's (spec D9)
    and its proof above easy `apply`, checked at minting; a lipogram's length is open, floored by
    its suite, and with no level above easy no level proof (ruling R83: its proof, the witness
    built at minting, is `by_proof`'s `constructed`); a constraints row's are its entry in
    `data/levels.toml`."""
    if instance.suite == "transforms":
        return "shaped", None if instance.level == "easy" else "construction"
    if instance.suite in ("lipograms", "chronogram", "turns"):
        return "open", None
    if instance.suite == "positions":
        # Spec D11 §6: one word per target letter; the witness built at minting is its proof.
        return "shaped", None
    if instance.suite == "vigilance":
        # Spec D11 §3: the row's own shape; its proof is the witness built at minting.
        return recorded_shape(instance.procedure_id), None
    return recorded_shape(instance.procedure_id), level_proof(instance.procedure_id, instance.level)


def run_composite(
    composite: Composite,
    rows: Mapping[str, Row],
    model: Model,
    params: SamplingParams,
    *,
    repair_rounds: int = 0,
    feedback: FeedbackMode = "located",
    source: InstanceRecord | None = None,
    sample: int | None = None,
) -> InstanceRecord:
    """A composite's chain and record (spec D8): graded by every component's checker and the
    composite floor; its row fields describe the composite (`InstanceRecord`)."""
    prompt, (turn, error, extraction, reports, length), repairs = _chain(
        composite, model, params, repair_rounds, feedback, source, sample
    )
    shapes = [recorded_shape(pid) for pid in composite.procedure_ids]
    return InstanceRecord(
        instance=composite,
        row_external_proof=False,
        family="+".join(sorted({rows[pid].family for pid in composite.procedure_ids})),
        prompt=prompt,
        completion=_completion(turn),
        error=error,
        extraction=extraction,
        report=None,
        repairs=repairs,
        length=length,
        row_shape="open" if all(s == "open" for s in shapes) else "shaped",
        level_proof=None if composite.level == "easy" else "construction",
        component_reports=_stored(composite, reports)[1],
        sample=sample,
    )


def run_task(
    task: Task,
    rows: Mapping[str, Row],
    model: Model,
    params: SamplingParams,
    *,
    repair_rounds: int = 0,
    feedback: FeedbackMode = "located",
    source: InstanceRecord | None = None,
    sample: int | None = None,
) -> InstanceRecord:
    """`run_instance` or `run_composite`, by the task's kind; with `source`, its first answer
    replayed (ruling R116); with `sample`, that sample of a K > 1 run (R180)."""
    options: dict[str, Any] = {
        "repair_rounds": repair_rounds,
        "feedback": feedback,
        "source": source,
        "sample": sample,
    }
    if isinstance(task, Composite):
        return run_composite(task, rows, model, params, **options)
    if is_conversation(task):
        if repair_rounds or source is not None:
            raise ValueError("a conversation has no repair rounds (ruling R119)")
        return run_conversation(task, rows[task.procedure_id], model, params, sample)
    return run_instance(task, rows[task.procedure_id], model, params, **options)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _fallback_provenance(plan: Sequence[Task]) -> dict[str, Any] | None:
    """Run-level provenance when nothing was scored (every answer errored or was refused).

    A check of the empty string on the first planned row: its provenance does not depend on the
    text, and no model answer is scored to obtain it.
    """
    if not plan:
        return None
    first = plan[0].components[0] if isinstance(plan[0], Composite) else plan[0]
    report = check(first.procedure_id, "", lang=first.lang, **first.params)
    return provenance_of(report)


def suite_word_source(suite: Suite, lang: Lang, level: Level) -> str:
    """Where a minted run of `suite` draws its words from, as its manifest's `word_source`
    records it (R184): each suite's own `word_source`, the constraints suite's by level."""
    if suite == "transforms":
        return transform_word_source(lang)
    if suite == "lipograms":
        return lipogram_word_source(lang)
    if suite == "chronogram":
        return chronogram_word_source(lang)
    if suite == "vigilance":
        return vigilance_word_source(lang)
    if suite == "turns":
        return turns_word_source(lang)
    if suite == "positions":
        return positions_word_source(lang)
    return word_source(lang, level)


def suite_fields(
    *,
    suite: Suite,
    lang: Lang,
    level: Level,
    ladder: Ladder,
    compose: int,
    repair_rounds: int,
    feedback: FeedbackMode,
    origin: Origin,
) -> dict[str, Any]:
    """The manifest fields a run's suite and settings decide under the installed bench: its
    version, floor, word source, templates, tables and constants. `run` records them, and
    `rescore` records them again for a stored run's settings (ruling R185). A version with a
    German entry (spec D18, R193) is `lang`'s, and the constants are `lang`'s."""
    composed = compose if compose != 1 else None
    transforms = suite == "transforms"
    lipograms = suite == "lipograms"
    chronogram = suite == "chronogram"
    vigilance = suite == "vigilance"
    turned = suite == "turns"
    positioned = suite == "positions"
    length = lipograms and ladder == "length"
    # A transform has no floor, and a length or chronogram run one per rung (spec D11 §1, §2).
    # A vigilance run's is the floor its open rows had (spec D11 §3; as ruling R79).
    floor = (
        None
        if transforms or length or chronogram or turned or positioned
        else LIPOGRAM_WORDS
        if lipograms
        else VIGILANCE_WORDS
        if vigilance
        else WORD_FLOORS[level]
    )
    return {
        "bench_version": __version__,
        "word_floor": floor,
        "levels_version": levels_version(),
        "prompt_template_version": version_in(PROMPT_TEMPLATE_VERSIONS, lang),
        "feedback_template_version": (
            version_in(FEEDBACK_TEMPLATE_VERSIONS, lang) if repair_rounds else None
        ),
        "feedback_mode": None if feedback == "located" else feedback,
        "feedback_mode_template_version": (
            None if feedback == "located" else version_in(FEEDBACK_MODE_TEMPLATE_VERSIONS, lang)
        ),
        "word_source": suite_word_source(suite, lang, level) if origin == "minted" else None,
        "taxonomy_version": taxonomy_version(),
        "compose": composed,
        "composition_version": composition_version() if composed else None,
        "composite_template_version": COMPOSITE_TEMPLATE_VERSION if composed else None,
        "suite": None if suite == "constraints" else suite,
        "transform_template_version": TRANSFORM_TEMPLATE_VERSION if transforms else None,
        "lipogram_template_version": (
            version_in(LIPOGRAM_TEMPLATE_VERSIONS, lang) if lipograms else None
        ),
        "lipogram_constants": ladder_constants(ladder, lang) if lipograms else None,
        "letter_frequencies_version": (
            letter_frequencies_version(lang) if lipograms or vigilance or turned else None
        ),
        "ladder": ladder if lipograms else None,
        "lipogram_length_template_version": (
            version_in(LIPOGRAM_LENGTH_TEMPLATE_VERSIONS, lang) if length else None
        ),
        "chronogram_template_version": (
            version_in(CHRONOGRAM_TEMPLATE_VERSIONS, lang) if chronogram else None
        ),
        "chronogram_constants": chronogram_constants(lang) if chronogram else None,
        "vigilance_template_version": (
            version_in(VIGILANCE_TEMPLATE_VERSIONS, lang) if vigilance else None
        ),
        "vigilance_constants": vigilance_constants(lang) if vigilance else None,
        "turns_template_version": TURNS_TEMPLATE_VERSION if turned else None,
        "turns_constants": turns_constants() if turned else None,
        "positions_template_version": POSITIONS_TEMPLATE_VERSION if positioned else None,
        "positions_constants": positions_constants() if positioned else None,
    }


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
    compose: int = 1,
    suite: Suite = "constraints",
    ladder: Ladder = "size",
    feedback: FeedbackMode = "located",
    first_answers: RunResult | None = None,
    samples: int = 1,
) -> RunResult:
    """Run every planned instance (the first `limit`, if given) and aggregate.

    With `journal`, the partial manifest and then each record are appended to it as they land
    (an existing journal is never overwritten: it may hold paid completions, so this raises
    `FileExistsError`); on any exception the journal keeps what was done and the exception
    propagates. `repair_rounds` bounds the feedback rounds per instance (0: single-turn).
    `level` is the difficulty (`levels`); a fixture run is easy only. `compose` k > 1 runs
    composites of k rows instead (spec D8); 1 is the single-row benchmark, unchanged. `suite`
    `"transforms"` runs the transform suite over transform `rows` (spec D9), `"lipograms"` the
    lipogram suite over its one row (D10), on `ladder` (`size` or `length`, D11 §1),
    `"chronogram"` the chronogram suite over its one row (D11 §2), `"vigilance"` the vigilance
    suite over its rows (D11 §3), `"turns"` conversations of accumulating lipograms and their
    controls over its one row (D11 §5; no repair rounds), `"positions"` word telestichs against
    word acrostics over its two rows (D11 §6). `feedback` is the score feedback's
    mode (D11 §4); a mode
    other than `located` needs repair rounds, since a single-turn run sends no feedback.

    With `first_answers`, a saved run of the same model, settings and plan, round 0 makes no
    call: each instance's first answer is the source record's, replayed and graded afresh, and
    only repairs are asked for (ruling R116). Every precondition is checked before any call
    (`FirstAnswersMismatch`). It needs repair rounds.

    With `samples` K > 1 (spec D16, ruling R180) each planned instance (the first `limit`) is
    asked K times, its samples adjacent, each its own chain seeded by `call_seed(task, s)`; the
    manifest records `samples` and each record its `sample`. A replay's source must be a run of
    the same K. K = 1 is the run as before.
    """
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    # Rulings R124, R133, R134: a paired plan's limit keeps every seed's group whole.
    kinds = len(rows) if suite == "positions" else None  # final re-review I3
    check_limit(suite, ladder, limit, kinds)
    if repair_rounds < 0:
        raise ValueError(f"repair_rounds must be at least 0, got {repair_rounds}")
    if feedback not in FEEDBACK_MODES:
        raise ValueError(f"feedback must be one of {FEEDBACK_MODES}, not {feedback!r}")
    if feedback != "located" and not repair_rounds:
        raise ValueError(f"feedback {feedback} needs repair rounds: no feedback is sent without")
    if first_answers is not None and not repair_rounds:
        raise ValueError("replayed first answers need repair rounds: nothing else is asked")
    if suite == "turns" and repair_rounds:
        # Ruling R119: a turn's feedback would restate its letters, which the suite withholds.
        raise ValueError("the turns suite has no repair rounds (spec D11 §5, ruling R119)")
    if repair_rounds and lang not in FEEDBACK_LANGS:
        # Before any model call: failing at the first repair would waste the answers paid for.
        raise ValueError(f"no feedback template for language {lang!r}")
    started = clock()
    if started.tzinfo is None:
        raise ValueError("the run clock must return a timezone-aware datetime")
    by_id = {row.procedure_id: row for row in rows}
    plan = plan_instances(
        rows,
        lang=lang,
        seed=seed,
        n=n,
        origin=origin,
        level=level,
        compose=compose,
        suite=suite,
        ladder=ladder,
    )
    if limit is not None:
        plan = plan[:limit]
    if not plan:
        raise ValueError("the plan is empty: no instances to run")
    # Before the first model call: a plan whose result would be refused is never paid for.
    check_plan(plan, suite, ladder, kinds)
    # Before the first model call: if this raised after the calls, a paid run would be lost.
    fallback_provenance = _fallback_provenance(plan)
    # Lazy: `checkers` imports `task_parts` from this module.
    from denckring_bench.checkers import checker_versions, suite_rows

    versions = checker_versions(plan, suite_rows(compose, level, by_id))
    upstream = upstream_source()
    bench = bench_source()
    settings = suite_fields(
        suite=suite,
        lang=lang,
        level=level,
        ladder=ladder,
        compose=compose,
        repair_rounds=repair_rounds,
        feedback=feedback,
        origin=origin,
    )

    def manifest(provenance: dict[str, Any] | None, finished: datetime | None = None) -> Manifest:
        return Manifest(
            denckring_provenance=provenance,
            checker_versions=versions,
            model_id=model.id,
            backend=model.backend,
            sampling=params,
            call_seed_rule=call_seed_rule(model.backend, samples),
            seed=seed,
            n=n if origin == "minted" else None,
            lang=lang,
            origin=origin,
            level=level,
            repair_rounds=repair_rounds,
            limit=limit,
            started_at=started.astimezone(UTC).isoformat(),
            finished_at=None if finished is None else finished.astimezone(UTC).isoformat(),
            python_version=platform.python_version(),
            upstream_source=upstream,
            bench_source=bench,
            first_answers_from=replay,
            samples=None if samples == 1 else samples,
            **settings,
        )

    # R180: each instance's samples adjacent; `None` marks the one sample of a K = 1 run.
    asked = [(task, None if samples == 1 else s) for task in plan for s in range(samples)]
    replay = None
    sources: list[InstanceRecord | None] = [None] * len(asked)
    if first_answers is not None:
        replay = FirstAnswers(
            model_id=first_answers.manifest.model_id,
            started_at=first_answers.manifest.started_at,
            records_sha256=records_digest(first_answers.records),
            thinking="dropped" if model.backend.name in API_BACKENDS else None,
        )
        # Before the first model call (and before the journal): a mismatch costs nothing.
        sources = list(_first_answers(first_answers, manifest(fallback_provenance), asked))

    records: list[InstanceRecord] = []
    with ExitStack() as stack:
        sink = None
        if journal is not None:
            sink = stack.enter_context(journal.open("x", encoding="utf-8", newline="\n"))
            sink.write(manifest(fallback_provenance).model_dump_json() + "\n")
            sink.flush()
        for (instance, sample), source in zip(asked, sources, strict=True):
            record = run_task(
                instance,
                by_id,
                model,
                params,
                repair_rounds=repair_rounds,
                feedback=feedback,
                source=source,
                sample=sample,
            )
            records.append(record)
            if sink is not None:
                sink.write(record.model_dump_json() + "\n")
                sink.flush()
    finished = clock()
    return RunResult(
        manifest=manifest(run_provenance(_answers(records)) or fallback_provenance, finished),
        aggregates=Aggregates.from_records(records, repair_rounds=repair_rounds),
        excluded=excluded,
        records=records,
    )


class FirstAnswersMismatch(ValueError):
    """A saved run cannot give this run its first answers (ruling R116)."""


#: Manifest fields a replayed run may differ from its source in (rulings R116, R117): the repair
#: settings, the run's own time, Python and bench checkout (the bench's grading inputs are the
#: versions compared), and tables that change aggregates but not a verdict. Every other field
#: must be equal, `denckring_provenance` and `upstream_source` among them: round 0 is graded
#: afresh, so another checker release, pack or data would give the same answer another verdict.
REPLAY_MAY_DIFFER = frozenset(
    {
        "repair_rounds",
        "feedback_template_version",
        "feedback_mode",
        "feedback_mode_template_version",
        "first_answers_from",
        "limit",
        "started_at",
        "finished_at",
        "python_version",
        "bench_source",
        "taxonomy_version",
        "letter_frequencies_version",
    }
)


def replay_mismatch(ours: Mapping[str, Any], theirs: Mapping[str, Any]) -> list[str]:
    """The manifest fields, as JSON, in which a source differs from this run where it may not
    (`REPLAY_MAY_DIFFER`), sorted; a field one side lacks counts as `None` there."""
    return sorted(
        key
        for key in ours.keys() | theirs.keys()
        if key not in REPLAY_MAY_DIFFER and ours.get(key) != theirs.get(key)
    )


#: The raw forms of a run's reasoning setting (R167, R168): `sampling.effort` and
#: `sampling.reasoning`, `backend.reasoning_sent`, and Ollama's `think` and `think_levels`. A
#: replay compares the level they give (`reasoning.level_of`), not the forms (final review).
_REASONING_FORMS: dict[str, frozenset[str]] = {
    "sampling": frozenset({"effort", "reasoning"}),
    "backend": frozenset({"reasoning_sent"}),
}
_OLLAMA_REASONING_FORMS = frozenset({"think", "think_levels"})


def _replay_view(manifest: Manifest, levelled: bool) -> dict[str, Any]:
    """`manifest` as JSON for `replay_mismatch`; when both runs have a level, without the raw
    forms of the reasoning setting, which `_first_answers` compares as levels."""
    data = manifest.model_dump(mode="json")
    if not levelled:
        return data
    for key, forms in _REASONING_FORMS.items():
        if isinstance(data.get(key), dict):
            data[key] = {k: v for k, v in data[key].items() if k not in forms}
    backend = data.get("backend")
    if isinstance(backend, dict) and isinstance(backend.get("ollama"), dict):
        info = backend["ollama"]
        backend["ollama"] = {k: v for k, v in info.items() if k not in _OLLAMA_REASONING_FORMS}
    return data


def _first_answers(
    source: RunResult, manifest: Manifest, plan: Sequence[tuple[Task, int | None]]
) -> list[InstanceRecord]:
    """The source record of each planned instance's sample (`(task, sample)`, R180), after
    checking the source fits this run: the same model, settings and versions
    (`REPLAY_MAY_DIFFER` aside; the reasoning setting compared as its level, `_replay_view`;
    `samples` among them), a record for every planned sample, in plan order, with this run's
    instance, sample and prompt."""
    ours_level, theirs_level = level_of(manifest), level_of(source.manifest)
    levelled = ours_level is not None and theirs_level is not None
    ours = _replay_view(manifest, levelled)
    theirs = _replay_view(source.manifest, levelled)
    differ = replay_mismatch(ours, theirs)
    if levelled and ours_level != theirs_level:
        differ.append(f"reasoning level {theirs_level}, this run {ours_level}")
    if differ:
        raise FirstAnswersMismatch(f"the saved run differs from this one in {', '.join(differ)}")
    if len(source.records) < len(plan):
        raise FirstAnswersMismatch(
            f"the saved run has {len(source.records)} records, this run plans {len(plan)}"
        )
    records = source.records[: len(plan)]
    for index, ((task, sample), record) in enumerate(zip(plan, records, strict=True)):
        if (
            record.instance != task
            or record.sample != sample
            or record.prompt != render_prompt(task)
        ):
            raise FirstAnswersMismatch(
                f"the saved run's record {index} is not this run's instance {index} or its prompt"
            )
    return records
