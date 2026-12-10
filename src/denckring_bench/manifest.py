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

**Levels** (`levels`). An instance with a word floor passes only if its checker is satisfied and
the floor is met, and scores the checker's score times `min(1, words/floor)`; every pass rate,
score and repair curve below uses that bench verdict (`passed`, `bench_score`), which at easy
is the checker's alone. The record keeps the checker's `Report` untouched beside the bench's
`LengthVerdict`, and a missed floor counts as the rule `below_word_floor` in `violation_rules`
and as class `length` in `failure_classes`. `checker_pass_at_1`, `checker_score_at_1` and
`by_length` report the checker's own verdict, so a length miss and a constraint miss stay apart.

**Composites** (spec D8, `composition`). A composite record's `instance` is a `Composite` and
its checker verdicts are `component_reports`, one untouched `Report` per component in component
order (`report` stays `None`); it passes when every component is satisfied and its floor met,
and scores the product of the components' scores times the length factor. Every rate above
then reads a composite as one answer (the joint verdict); `failure_classes` and
`violation_rules` count its components' violations; `Aggregates.composite` adds the rates by k,
the mean component pass rate, the pass rate per row as a component and the redraw totals. The
composite-only fields are left out of the JSON when unset, so a single-row record, manifest and
aggregate serialise exactly as before composites.

**Transforms** (spec D9, `transforms`). A transform run is its own suite: its records are
transform instances only, graded by their row's checker as single rows are, and its aggregates
are the single-row ones over them, plus `by_row`. Its manifest records `suite` and
`transform_template_version`; a constraints run omits both, and `by_row`, from the JSON.

**Lipograms** (spec D10, `lipograms`). A lipogram run is its own suite too: its records are
lipogram instances only, graded by the checker and the suite's floor (`floor_of`: the instance
carries none, ruling R78), and its aggregates are the single-row ones plus `by_size`,
`mean_forbidden_hits` and `letter_avoidance` (spec D11's shared metrics, `letters`). Its
manifest records `suite`, `lipogram_template_version`, `lipogram_constants` and
`letter_frequencies_version`; every other run omits them, and those aggregates, from the JSON.

Its length ladder (spec D11 §1) records `ladder="length"` and
`lipogram_length_template_version`, and its records are length rungs only (`Instance.words`),
graded against their window (`floor_of`, `ceiling_of`); its aggregates replace `by_size` with
`by_words` (pass@1 with its Wilson interval and the shared letter metrics per rung) and add
`slip_rate` (λ and W50). A size-ladder run records `ladder="size"`; one written before ladders
has none, and is a size run.

**Chronograms** (spec D11 §2, `chronograms`). A chronogram run is its own suite: its records
are chronogram instances only, each graded by the checker and its rung's floor (`floor_of`:
`Instance.words`, no ceiling); its aggregates add pass@1's Wilson interval and `chronogram`
(per rung pass@1 with its Wilson interval, and the answers' total's distance from the year).
Its manifest records `suite`, `chronogram_template_version` and `chronogram_constants`; every
other run omits them, and that aggregate, from the JSON.

**Vigilance** (spec D11 §3, `vigilance`). A vigilance run is its own suite: its records are
vigilance instances of the suite's rows, each graded by its row's checker and its floor
(`floor_of`: `Instance.words`, none for `serial_lipogram`); its aggregates add pass@1's Wilson
interval and `vigilance` (per row pass@1 with its Wilson interval, and D11's letter metrics for
the rows whose failures are forbidden letters, per row and pooled). Its manifest records `suite`,
`vigilance_template_version`, `vigilance_constants` and `letter_frequencies_version`; every other
run omits the first three, and that aggregate, from the JSON.

**Turns** (spec D11 §5, `turns`). A turns run is its own suite: its records are conversations
(an `Instance` with `turns` > 1) and their single-turn controls (`turns` = 1), never one turn
built from a conversation. A conversation's record is its first turn, as any record's first
answer is, with its later turns in `later_turns` (omitted from every other record's JSON); each
turn is graded on its own text with the turn's cumulative set and window. The single-row
aggregates count answers, each turn asked and each control (`_answers`, ruling R121), so its
tokens, extraction and failure classes are every call's; `turns` adds the headline, conversation
pass@1 with its Wilson interval, and each turn's, retention and the control's. Its manifest
records `suite`, `turns_template_version`, `turns_constants` and `letter_frequencies_version`;
every other run omits them, and that aggregate, from the JSON.

**Positions** (spec D11 §6, `positions`). A positions run is its own suite: its records are
word telestichs and word acrostics, each graded by its checker alone (no floor: the target
fixes the words); its aggregates add pass@1's Wilson interval and `positions` (by kind, by
target length and by both, each with its Wilson interval, and the paired gap between the kinds
over the seeds and lengths both kinds scored). Its manifest records `suite`,
`positions_template_version` and `positions_constants`; every other run omits them, and that
aggregate, from the JSON.

**Feedback modes** (spec D11 §4). A run's repair rounds give `located` feedback (D5's) unless
its manifest records `feedback_mode` `count` or `blind`, with `feedback_mode_template_version`;
a located run omits both from the JSON. One run has one mode, so its `repair_at_k` is that
mode's (`Manifest.feedback`); the modes compare across runs, exactly over one set of first
answers when each replays them from a saved run (`first_answers_from`, ruling R116).

`InstanceRecord` lives here rather than in `run.py` so the data layer does not import the loop;
`run.py` re-exports it.
"""

import hashlib
import json
import math
import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Literal, get_args

from denckring import Lang, Report
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)
from pydantic_core import to_json

from denckring_bench.composition import Composite
from denckring_bench.extract import Extraction, ExtractionStatus
from denckring_bench.letters import LetterAvoidance, SlipRate, forbidden_hits
from denckring_bench.levels import LengthVerdict, Level, Proof, Shape
from denckring_bench.limits import group_size, limit_refusal, split_groups
from denckring_bench.lipograms import (
    ceiling_words,
    floor_words,
    ladder_of,
)
from denckring_bench.mint import Instance
from denckring_bench.models import SERVER_STOP, Backend, Completion, SamplingParams
from denckring_bench.prompts import FeedbackMode
from denckring_bench.stats import mcnemar_exact_p, wilson_interval
from denckring_bench.taxonomy import UNCLASSIFIED, failure_class
from denckring_bench.templates import Ladder
from denckring_bench.tiers import Exclusion
from denckring_bench.turns import ceiling_words as turn_ceiling
from denckring_bench.turns import is_control, is_conversation, turn_instance
from denckring_bench.turns import letter_report as turn_letter_report
from denckring_bench.upstream import BenchSource, UpstreamSource
from denckring_bench.vigilance import LETTER_ROWS, forbidden_letters, letter_report

#: Statuses that failed extraction. A model error (no completion at all) counts too.
_FAILED: tuple[ExtractionStatus, ...] = ("empty", "ambiguous", "refused")


def _omit_none(data: Any, keys: Iterable[str]) -> Any:
    """`data` without those of `keys` whose value is `None`: composite-only fields, so a
    single-row object serialises exactly as it did before composites."""
    if isinstance(data, dict):
        for key in keys:
            if key in data and data[key] is None:
                del data[key]
    return data


def floor_of(instance: Instance | Composite) -> int | None:
    """The word floor an answer to `instance` is graded against: a lipogram's is its suite's,
    `LIPOGRAM_WORDS` (spec D10; ruling R78: not on the instance, which keeps `word_floor` for the
    levels) or its length rung's W (D11 §1), any other's its own `word_floor`."""
    if isinstance(instance, Instance) and instance.suite == "lipograms":
        return floor_words(instance)
    if isinstance(instance, Instance) and instance.suite in ("chronogram", "vigilance", "turns"):
        # Spec D11 §2: the rung's floor; §3: the row's, if it has one; §5: a turn's or control's.
        return instance.words
    return instance.word_floor


def ceiling_of(instance: Instance | Composite) -> int | None:
    """The word ceiling an answer to `instance` is graded against: a length-ladder lipogram's
    window's (spec D11 §1), a turn's or a turns control's (§5); no other instance has one."""
    if isinstance(instance, Instance) and instance.suite == "lipograms":
        return ceiling_words(instance)
    if isinstance(instance, Instance) and instance.suite == "turns":
        return turn_ceiling(instance)
    return None


def _graded(report: Report | None, components: list[Report] | None) -> list[Report] | None:
    """One answer's checker reports: the single row's, or every component's; `None` unscored."""
    if report is not None and components is not None:
        raise ValueError("an answer has a single row's report or its components', not both")
    if report is not None:
        return [report]
    return components


class RepairAttempt(BaseModel):
    """One round of feedback and the model's revised answer (spec D5, ruling R34)."""

    model_config = ConfigDict(frozen=True)

    #: The feedback message, rendered from the previous attempt's `Report` alone.
    prompt: str
    completion: Completion | None
    error: str | None
    extraction: Extraction | None
    report: Report | None
    #: The bench's length verdict on this answer; `None` without a floor or without a text.
    length: LengthVerdict | None = None
    #: A composite answer's component `Report`s, in component order; `None` for a single row
    #: (whose verdict is `report`) and for an unscored answer. Omitted from the JSON when unset.
    component_reports: list[Report] | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        return _omit_none(handler(self), ("component_reports",))

    @property
    def reports(self) -> list[Report] | None:
        """The answer's checker reports (`_graded`); `None` when it was not scored."""
        return _graded(self.report, self.component_reports)


class ConversationTurn(BaseModel):
    """A later turn of a conversation (spec D11 §5): its prompt, which names only the letter it
    adds, and the model's answer, graded on its own text with the turn's cumulative set and
    window."""

    model_config = ConfigDict(frozen=True)

    prompt: str
    completion: Completion | None
    error: str | None
    extraction: Extraction | None
    report: Report | None
    length: LengthVerdict | None = None


Graded = Report | Sequence[Report]


def _as_list(report: Graded) -> list[Report]:
    return [report] if isinstance(report, Report) else list(report)


def passed(report: Graded | None, length: LengthVerdict | None) -> bool:
    """The bench's verdict on one answer: scored, every checker report satisfied (a single
    row's, or a composite's components'), and any floor met."""
    if report is None:
        return False
    return all(r.satisfied for r in _as_list(report)) and (length is None or length.met)


def bench_score(report: Graded, length: LengthVerdict | None) -> float:
    """The checker's score (a composite's: the product of its components') times
    `min(1, words/floor)`; the checker's alone without a floor."""
    score = math.prod(r.score for r in _as_list(report))
    return score * (1.0 if length is None else length.factor)


class InstanceRecord(BaseModel):
    """One instance, everything that happened to it, and its verdict."""

    model_config = ConfigDict(frozen=True)

    #: A single-row instance, or with `--compose k` a `Composite` (spec D8).
    instance: Instance | Composite
    #: The row's existence proof was external (spec D4), not constructed. A composite's is its
    #: constructed witness: `False`.
    row_external_proof: bool
    #: The row's family; a composite's is its components' families, distinct, sorted, joined
    #: by `+`.
    family: str
    prompt: str
    completion: Completion | None
    #: `ExceptionType: message` when the model call failed with an API or transport error
    #: (rulings R22, R54); the instance is then unscored.
    error: str | None
    extraction: Extraction | None
    #: denckring's `Report` in full; `None` unless the extraction was `fenced` or `bare`.
    report: Report | None
    #: Repair rounds, in order. A scored answer the bench failed gets score feedback (its floor
    #: line first, if missed); an `empty` or `ambiguous` one a format message (ruling R41). The
    #: chain ends at the first attempt the bench passes, a `refused` one, a model error or an
    #: answer cut off at `max_tokens` (R44), or after the run's `repair_rounds`.
    repairs: list[RepairAttempt] = Field(default_factory=list)
    #: The bench's length verdict on the first answer (`levels`); `None` when the instance has no
    #: floor or the answer no text, and for results written before levels.
    length: LengthVerdict | None = None
    #: The row's shape in `data/levels.toml`; `None` for results written before levels. A
    #: composite is `open` when every component is (then, above easy, it has a floor).
    row_shape: Shape | None = None
    #: The row's satisfiability flag at the instance's level (spec D4); `None` at easy, where
    #: `row_external_proof` is the proof. A composite's above easy is `construction`: its
    #: witness was built and checked when it was minted.
    level_proof: Proof | None = None
    #: A composite's first-answer component `Report`s, in component order, each untouched;
    #: `None` for a single row (whose verdict is `report`) and for an unscored answer. Omitted
    #: from the JSON when unset.
    component_reports: list[Report] | None = None
    #: A conversation's turns after the first (spec D11 §5), in order; the record's own prompt,
    #: answer and verdict are its first turn's. A conversation ends early only at a failed
    #: call, the turns after it never asked. `None`, and omitted from the JSON, for every other
    #: record.
    later_turns: list[ConversationTurn] | None = None
    #: The turns of a conversation (numbered from 1) whose answer was a refusal or had no text,
    #: and so went back to the model as `prompts.TURN_PLACEHOLDER` before the next turn (ruling
    #: R125); `None`, and omitted from the JSON, when none was.
    placeholder_turns: list[int] | None = None
    #: Which of the instance's samples this is, 0..K-1, in a run with `samples` K > 1 (spec D16,
    #: ruling R180); `None`, and omitted from the JSON, in a run of one sample.
    sample: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _turns_fit_the_instance(self) -> "InstanceRecord":
        conversation = isinstance(self.instance, Instance) and is_conversation(self.instance)
        if conversation and (self.later_turns is None or self.repairs):
            raise ValueError("a conversation records its later turns and no repairs")
        if not conversation and self.later_turns is not None:
            raise ValueError("only a conversation has later turns")
        if conversation:
            assert isinstance(self.instance, Instance) and self.instance.turns is not None
            errors = [self.error, *(t.error for t in self.later_turns or [])]
            short = len(errors) < self.instance.turns and errors[-1] is None
            if len(errors) > self.instance.turns or short or any(errors[:-1]):
                raise ValueError(
                    f"a conversation asks its {self.instance.turns} turns and ends early only "
                    "at a failed call"
                )
        if self.placeholder_turns is not None:
            asked = 1 + len(self.later_turns or [])
            if (
                not conversation
                or not self.placeholder_turns
                or not all(1 <= t < asked for t in self.placeholder_turns)
            ):
                raise ValueError("placeholder turns are earlier turns of a conversation")
        return self

    @model_validator(mode="after")
    def _reports_fit_the_instance(self) -> "InstanceRecord":
        composite = isinstance(self.instance, Composite)
        answers = [(self.report, self.component_reports)]
        answers += [(a.report, a.component_reports) for a in self.repairs]
        for report, parts in answers:
            if report is not None and composite:
                raise ValueError("a composite answer is graded by its component reports")
            if parts is not None and not (
                isinstance(self.instance, Composite) and len(parts) == self.instance.k
            ):
                raise ValueError("component reports need a composite, one per component")
        return self

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        return _omit_none(
            handler(self), ("component_reports", "later_turns", "placeholder_turns", "sample")
        )

    @property
    def reports(self) -> list[Report] | None:
        """The first answer's checker reports (`_graded`); `None` when it was not scored."""
        return _graded(self.report, self.component_reports)


class RescoredFrom(BaseModel):
    """The run a re-scored run was re-checked from (spec D17, ruling R185)."""

    model_config = ConfigDict(frozen=True)

    #: The source file's name and the SHA-256 of its bytes.
    name: str
    sha256: str


class FirstAnswers(BaseModel):
    """Where a replayed run's first answers came from (spec D11 §4, ruling R116)."""

    model_config = ConfigDict(frozen=True)

    #: The source run's `model_id` and `started_at`.
    model_id: str
    started_at: str
    #: SHA-256 of the source's records as canonical JSON (`records_digest`).
    records_sha256: str
    #: `dropped` when the backend's replay leaves out the first answer's thinking (an API
    #: backend, `models.API_BACKENDS`); `None`, and omitted from the JSON, when nothing is
    #: dropped (Ollama never replays thinking, R58; a fake has none).
    thinking: Literal["dropped"] | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        return _omit_none(handler(self), ("thinking",))


def records_digest(records: Sequence["InstanceRecord"]) -> str:
    """SHA-256 of `records` as canonical JSON (sorted keys), the source a replay names."""
    data = [record.model_dump(mode="json") for record in records]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    bench_version: str
    #: `Report.provenance` less its per-check fields, identical across every scored record;
    #: `None` if nothing was scored (`run` then falls back to `provenance_of` an empty check).
    denckring_provenance: dict[str, Any] | None
    #: Every planned row's `checker_version`, and its delegates' (R183); the fingerprint pins
    #: these instead of package versions. `None`, and omitted from the JSON, for results
    #: written before D17, whose fingerprint keeps its old formula.
    checker_versions: dict[str, int] | None = None
    model_id: str
    #: Which kind of model answered (`anthropic`, `ollama` or `fake`) and, for a local model,
    #: the server version, weights digest, family, size, quantisation, `think` and `num_ctx`;
    #: `None` for results written before it existed (all Anthropic or fake).
    backend: Backend | None = None
    sampling: SamplingParams
    #: How each call's sampling seed was derived (`run.CALL_SEED_RULE`) when the backend sends
    #: one (Ollama); `None` when it takes none (Anthropic, fakes) and the seed went unused.
    call_seed_rule: str | None = None
    #: The run id instances are minted from. A fixture run mints nothing, so there it only
    #: names the run: fixture instances do not depend on it.
    seed: int
    #: Instances minted per row (per set size in a lipogram run, spec D10; conversations, each
    #: with its control, in a turns run, D11 §5); `None` for a fixture run, whose plan is every
    #: fixture instance whatever `n` is.
    n: int | None
    lang: Lang
    origin: Literal["minted", "fixture"]
    #: The difficulty level (`levels`); results written before levels are easy.
    level: Level = "easy"
    #: The word floor open rows had at this level; `None` at easy. A lipogram run's is the
    #: suite's, `LIPOGRAM_WORDS`, for every instance (spec D10, ruling R79).
    word_floor: int | None = None
    #: `levels.levels_version()`, the hash of `data/levels.toml` (row shapes and satisfiability
    #: flags); `None` for results written before levels.
    levels_version: str | None = None
    #: `prompts.PROMPT_TEMPLATE_VERSION`. In a transform or lipogram run it covers only the fence
    #: instruction, the one part of the constraints wrapper those prompts read (review M3).
    #: This and every template version below with a per-language table (`prompts.*_VERSIONS`,
    #: spec D18, R193) is the entry of the run's `lang`, as are the constants.
    prompt_template_version: str
    #: Rounds of violation feedback allowed per instance; 0 is a single-turn run. Defaults
    #: here and on the repair aggregates are the K = 0 values, so results written before repair@k
    #: existed still load.
    repair_rounds: int = 0
    #: `prompts.FEEDBACK_TEMPLATE_VERSION`; `None` when `repair_rounds` is 0 (no feedback sent).
    #: In a transform run it covers only the format messages; the score feedback is
    #: `transform_template_version`'s (ruling R73).
    feedback_template_version: str | None = None
    #: The score feedback's mode (spec D11 §4): `count` or `blind`; `None`, and omitted from the
    #: JSON, for `located` (D5's feedback) and every result written before modes. Needs
    #: `repair_rounds`.
    feedback_mode: Literal["count", "blind"] | None = None
    #: `prompts.FEEDBACK_MODE_TEMPLATE_VERSION`, the `count` and `blind` text; with
    #: `feedback_mode` only.
    feedback_mode_template_version: str | None = None
    #: The saved run whose first answers this run's round 0 copies and re-grades instead of
    #: calling the model (spec D11 §4, ruling R116); `None`, and omitted from the JSON, for a run
    #: that asked for its own. Needs `repair_rounds`.
    first_answers_from: FirstAnswers | None = None
    #: `mint.word_source(lang, level)`; `None` for a fixture run, which draws no words.
    word_source: str | None
    #: The first `limit` planned instances ran (`None`: all). In a paired plan it is a multiple
    #: of one seed's group, so no pair or rung set is split (`limits`; rulings R124, R133, R134).
    limit: int | None
    #: UTC, ISO-8601, taken when the run started.
    started_at: str
    #: UTC, ISO-8601, taken when the last record was done (R175); `None`, and omitted from the
    #: JSON, for a result written before it existed and in a journal's first line.
    finished_at: str | None = None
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
    #: The rows per composite (`--compose k`, spec D8); `None`, and omitted from the JSON, for
    #: a single-row run (k = 1).
    compose: int | None = None
    #: `composition.composition_version()`, the hash of `data/composition.toml` (roles and
    #: excluded pairs); with `compose` only.
    composition_version: str | None = None
    #: `prompts.COMPOSITE_TEMPLATE_VERSION`, the composite wrapper and feedback (ruling R61);
    #: with `compose` only.
    composite_template_version: str | None = None
    #: The run's suite: `"transforms"` (spec D9), `"lipograms"` (D10), `"chronogram"`,
    #: `"vigilance"`, `"turns"` or `"positions"` (D11 §2, §3, §5, §6); `None`, and omitted from
    #: the JSON, for a constraints run (and every result written before transforms).
    suite: (
        Literal["transforms", "lipograms", "chronogram", "vigilance", "turns", "positions"] | None
    ) = None
    #: `prompts.TRANSFORM_TEMPLATE_VERSION`: the transform wrapper, templates and drawing
    #: constants; with `suite="transforms"` only.
    transform_template_version: str | None = None
    #: `prompts.LIPOGRAM_TEMPLATE_VERSION`: the lipogram template, its letter rendering and the
    #: drawing constants; with `suite="lipograms"` only.
    lipogram_template_version: str | None = None
    #: `lipograms.drawing_constants()` as the run drew with them (sizes, letters, floors, the
    #: lexicon's SHA-256); with `suite="lipograms"` only.
    lipogram_constants: dict[str, Any] | None = None
    #: `letters.letter_frequencies_version()`, the hash of the table the run's avoidance ratio
    #: was computed with (spec D11); with `suite="lipograms"`, `"vigilance"` or `"turns"` only,
    #: and `None` for lipogram results written before it existed.
    letter_frequencies_version: str | None = None
    #: The lipogram suite's ladder (spec D11 §1): `size` (D10) or `length`; with
    #: `suite="lipograms"` only, and `None` for lipogram results written before ladders, which
    #: are size runs.
    ladder: Ladder | None = None
    #: `prompts.LIPOGRAM_LENGTH_TEMPLATE_VERSION`: the length ladder's template, window feedback
    #: and constants; with `ladder="length"` only.
    lipogram_length_template_version: str | None = None
    #: `prompts.CHRONOGRAM_TEMPLATE_VERSION`: the chronogram template and drawing constants; with
    #: `suite="chronogram"` only (spec D11 §2).
    chronogram_template_version: str | None = None
    #: `chronograms.constants()` as the run drew with them (rungs, years, the numeral values, the
    #: lexicon's SHA-256); with `suite="chronogram"` only.
    chronogram_constants: dict[str, Any] | None = None
    #: `prompts.VIGILANCE_TEMPLATE_VERSION`: the rows' templates, the floor line and the drawing
    #: constants; with `suite="vigilance"` only (spec D11 §3).
    vigilance_template_version: str | None = None
    #: `vigilance.constants()` as the run drew with them (rows, floor, narrowed draws, the
    #: lexicon's SHA-256); with `suite="vigilance"` only.
    vigilance_constants: dict[str, Any] | None = None
    #: `prompts.TURNS_TEMPLATE_VERSION`: the turns templates and drawing constants; with
    #: `suite="turns"` only (spec D11 §5).
    turns_template_version: str | None = None
    #: `turns.constants()` as the run drew with them (turns, the turn and control windows, the
    #: letters, the lexicon's SHA-256); with `suite="turns"` only.
    turns_constants: dict[str, Any] | None = None
    #: `prompts.POSITIONS_TEMPLATE_VERSION`: the positions templates, the target's rendering and
    #: the drawing constants; with `suite="positions"` only (spec D11 §6).
    positions_template_version: str | None = None
    #: `positions.constants()` as the run drew with them (kinds, target lengths, unit, the
    #: eligibility rule, the lexicon's SHA-256); with `suite="positions"` only.
    positions_constants: dict[str, Any] | None = None
    #: How many times each planned instance was asked (`--samples` K, spec D16, ruling R180);
    #: `None`, and omitted from the JSON, for K = 1 and every result written before it. How
    #: precisely a suite was measured, not what it is (`pooling.PRECISION_FIELDS`).
    samples: int | None = Field(default=None, ge=2)
    #: The stored run this one re-checked under the installed versions (`rescore`, spec D17,
    #: ruling R185); `None`, and omitted from the JSON, for a run that called its model.
    rescored_from: RescoredFrom | None = None

    @model_validator(mode="after")
    def _composite_fields_together(self) -> "Manifest":
        fields = (self.compose, self.composition_version, self.composite_template_version)
        if any(f is None for f in fields) and any(f is not None for f in fields):
            raise ValueError(
                "compose, composition_version and composite_template_version go together"
            )
        if self.compose is not None and self.compose < 2:
            raise ValueError(f"a composite run composes at least 2 rows, not {self.compose}")
        if (self.suite == "transforms") != (self.transform_template_version is not None):
            raise ValueError("suite and transform_template_version go together")
        lipogram = (self.lipogram_template_version, self.lipogram_constants)
        if any((f is not None) != (self.suite == "lipograms") for f in lipogram):
            raise ValueError(
                "suite lipograms, lipogram_template_version and lipogram_constants go together"
            )
        if self.letter_frequencies_version is not None and self.suite not in (
            "lipograms",
            "vigilance",
            "turns",
        ):
            raise ValueError(
                "letter_frequencies_version goes with suite lipograms, vigilance or turns"
            )
        if (self.feedback_mode is None) != (self.feedback_mode_template_version is None):
            raise ValueError("feedback_mode and feedback_mode_template_version go together")
        if self.feedback_mode is not None and not self.repair_rounds:
            raise ValueError(f"feedback {self.feedback_mode} needs repair rounds")
        if self.first_answers_from is not None and not self.repair_rounds:
            raise ValueError("replayed first answers need repair rounds")
        if self.suite is not None and self.compose is not None:
            raise ValueError(f"{self.suite} are not composed (spec D9, D10)")
        if self.suite == "lipograms" and self.level != "easy":
            raise ValueError(f"the lipogram suite is not levelled: easy, not {self.level!r}")
        if self.ladder is not None and self.suite != "lipograms":
            raise ValueError("ladder goes with suite lipograms only")
        length = self.ladder == "length"
        if length != (self.lipogram_length_template_version is not None):
            raise ValueError("ladder length and lipogram_length_template_version go together")
        if self.lipogram_constants is not None and length != ("lengths" in self.lipogram_constants):
            raise ValueError("a length ladder's constants, and only its, list the lengths")
        if length and self.word_floor is not None:
            raise ValueError("a length ladder has a floor per rung, not one word_floor")
        chronogram = (self.chronogram_template_version, self.chronogram_constants)
        if any((f is not None) != (self.suite == "chronogram") for f in chronogram):
            raise ValueError(
                "suite chronogram, chronogram_template_version and chronogram_constants go together"
            )
        if self.suite == "chronogram" and self.level != "easy":
            raise ValueError(f"the chronogram suite is not levelled: easy, not {self.level!r}")
        if self.suite == "chronogram" and self.word_floor is not None:
            raise ValueError("a chronogram run has a floor per rung, not one word_floor")
        if self.chronogram_constants is not None and "rungs" not in self.chronogram_constants:
            raise ValueError("a chronogram run's constants list its rungs")
        vigilant = self.suite == "vigilance"
        vigilance = (self.vigilance_template_version, self.vigilance_constants)
        if any((f is not None) != vigilant for f in vigilance) or (
            vigilant and self.letter_frequencies_version is None
        ):
            raise ValueError(
                "suite vigilance, vigilance_template_version, vigilance_constants and "
                "letter_frequencies_version go together"
            )
        if self.suite == "vigilance" and self.level != "easy":
            raise ValueError(f"the vigilance suite is not levelled: easy, not {self.level!r}")
        if self.vigilance_constants is not None and (
            not {"rows", "vigilance_words"} <= set(self.vigilance_constants)
            or self.word_floor != self.vigilance_constants["vigilance_words"]
        ):
            raise ValueError("a vigilance run's constants list its rows, and its floor is theirs")
        self._check_turns()
        self._check_positions()
        # Rulings R124, R133, R134: a paired plan's limit keeps every seed's group whole. A
        # positions group depends on the kinds planned, which the records say
        # (`RunResult._records_keep_whole_groups`; final re-review I3).
        if self.suite != "positions" and (
            why := limit_refusal(self.suite, self.lipogram_ladder, self.limit)
        ):
            raise ValueError(why)
        return self

    def _check_positions(self) -> None:
        """A positions run (spec D11 §6) records its version and constants together, at easy,
        with no floor, and constants that list its kinds and target lengths."""
        positioned = self.suite == "positions"
        fields = (self.positions_template_version, self.positions_constants)
        if any((f is not None) != positioned for f in fields):
            raise ValueError(
                "suite positions, positions_template_version and positions_constants go together"
            )
        if not positioned:
            return
        if self.level != "easy" or self.word_floor is not None:
            raise ValueError("the positions suite is easy, with no floor: the target fixes it")
        if not {"kinds", "lengths", "unit"} <= set(self.positions_constants or {}):
            raise ValueError("a positions run's constants list its kinds, lengths and unit")

    def _check_turns(self) -> None:
        """A turns run (spec D11 §5) records its version, constants and letter table together,
        at easy, with a floor per turn and per control, and no repair rounds."""
        turned = self.suite == "turns"
        fields = (self.turns_template_version, self.turns_constants)
        if any((f is not None) != turned for f in fields) or (
            turned and self.letter_frequencies_version is None
        ):
            raise ValueError(
                "suite turns, turns_template_version, turns_constants and "
                "letter_frequencies_version go together"
            )
        if not turned:
            return
        if self.level != "easy" or self.word_floor is not None:
            raise ValueError("the turns suite is easy, with a floor per turn and per control")
        if self.repair_rounds:
            raise ValueError("a turns run has no repair rounds (ruling R119)")
        found = self.turns_constants or {}
        if not {"turns", "turn_words", "turn_ceiling", "control_words"} <= set(found):
            raise ValueError("a turns run's constants give its turns and their windows")

    @property
    def feedback(self) -> FeedbackMode:
        """The run's feedback mode, `located` when none is recorded (spec D11 §4)."""
        return self.feedback_mode or "located"

    @property
    def lipogram_ladder(self) -> Ladder | None:
        """The lipogram ladder the run's records belong to (`size` for a lipogram result
        written before ladders); `None` outside the lipogram suite."""
        if self.suite != "lipograms":
            return None
        return self.ladder or "size"

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        return _omit_none(handler(self), _OPTIONAL_MANIFEST_FIELDS)


_OPTIONAL_MANIFEST_FIELDS = (
    "finished_at",
    "feedback_mode",
    "feedback_mode_template_version",
    "first_answers_from",
    "compose",
    "composition_version",
    "composite_template_version",
    "suite",
    "transform_template_version",
    "lipogram_template_version",
    "lipogram_constants",
    "letter_frequencies_version",
    "ladder",
    "lipogram_length_template_version",
    "chronogram_template_version",
    "chronogram_constants",
    "vigilance_template_version",
    "vigilance_constants",
    "turns_template_version",
    "turns_constants",
    "positions_template_version",
    "positions_constants",
    "samples",
    "checker_versions",
    "rescored_from",
)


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
    def from_records(cls, records: list[InstanceRecord], *, checker: bool = False) -> "Breakdown":
        """The bench's verdicts, or with `checker` the checker's alone (length ignored)."""
        scored = [
            (reports, None if checker else r.length)
            for r in records
            if (reports := r.reports) is not None
        ]
        satisfied = sum(passed(report, length) for report, length in scored)
        return cls(
            instances=len(records),
            scored=len(scored),
            pass_at_1=_rate(satisfied, len(scored)),
            score_at_1=_rate(sum(bench_score(rep, length) for rep, length in scored), len(scored)),
            pass_at_1_strict=_rate(satisfied, len(records)),
        )


def _group(
    records: list[InstanceRecord],
    key: Callable[[InstanceRecord], str | None],
    *,
    checker: bool = False,
) -> dict[str, Breakdown]:
    """Breakdowns by `key`; a record whose key is `None` is left out."""
    groups: dict[str, list[InstanceRecord]] = {}
    for record in records:
        if (name := key(record)) is not None:
            groups.setdefault(name, []).append(record)
    return {
        name: Breakdown.from_records(group, checker=checker)
        for name, group in sorted(groups.items())
    }


def _length_key(record: InstanceRecord) -> str:
    """`no_floor`, `unscored` (a floor but no text), `met` or `missed`."""
    if floor_of(record.instance) is None:
        return "no_floor"
    if record.length is None:
        return "unscored"
    return "met" if record.length.met else "missed"


class CompositeAggregates(BaseModel):
    """What a composite run adds to the aggregates (spec D8): the joint verdict by k, the
    components' own, and the draws. A component passes when its checker is satisfied: the floor
    is the composite's, not a component's."""

    model_config = ConfigDict(frozen=True)

    #: The bench's (joint) verdict by k, the rows per composite; the headline rates of a
    #: composite run are these, since a run has one k.
    by_k: dict[str, Breakdown]
    #: Components of scored composites, and the share their checkers satisfied: the mean
    #: component pass rate, beside the joint `pass_at_1` (the gap is the cost of conjunction).
    components_scored: int
    component_pass_rate: float | None
    #: The mean of those components' checker scores.
    component_score: float | None
    #: Each row as a component: `instances` the composites that drew it, `scored` those
    #: scored, `pass_at_1` and `score_at_1` its checker's verdict there, `pass_at_1_strict` over
    #: every draw.
    by_row: dict[str, Breakdown]
    #: Draws `mint_composite` made in all (`Composite.attempts` summed), and the redraws among
    #: them (draws without a usable composite).
    attempts: int
    redraws: int

    @classmethod
    def from_records(cls, records: list[InstanceRecord]) -> "CompositeAggregates":
        """Over the composite records among `records`."""
        composites = [r for r in records if isinstance(r.instance, Composite)]
        by_k: dict[str, list[InstanceRecord]] = {}
        draws: dict[str, list[Report | None]] = {}
        parts: list[Report] = []
        attempts = 0
        for record in composites:
            assert isinstance(record.instance, Composite)  # narrowed above
            attempts += record.instance.attempts
            by_k.setdefault(str(record.instance.k), []).append(record)
            reports = record.reports
            parts += reports or []
            for index, pid in enumerate(record.instance.procedure_ids):
                draws.setdefault(pid, []).append(None if reports is None else reports[index])
        return cls(
            by_k={k: Breakdown.from_records(group) for k, group in sorted(by_k.items())},
            components_scored=len(parts),
            component_pass_rate=_rate(sum(p.satisfied for p in parts), len(parts)),
            component_score=_rate(sum(p.score for p in parts), len(parts)),
            by_row={pid: _component_breakdown(found) for pid, found in sorted(draws.items())},
            attempts=attempts,
            redraws=attempts - len(composites),
        )


def _component_breakdown(draws: list[Report | None]) -> Breakdown:
    """A row's verdicts as a component: one report per draw, `None` where unscored."""
    scored = [d for d in draws if d is not None]
    satisfied = sum(d.satisfied for d in scored)
    return Breakdown(
        instances=len(draws),
        scored=len(scored),
        pass_at_1=_rate(satisfied, len(scored)),
        score_at_1=_rate(sum(d.score for d in scored), len(scored)),
        pass_at_1_strict=_rate(satisfied, len(draws)),
    )


class LengthRung(Breakdown):
    """One rung of the lipogram length ladder (spec D11 §1): the bench's verdict, pass@1's
    Wilson interval and the shared letter metrics over the rung's scored round-0 answers."""

    #: The window the rung's answers were held to.
    floor: int
    ceiling: int
    #: Wilson's interval on `pass_at_1` (ruling R92); `None` with nothing scored.
    pass_at_1_low: float | None
    pass_at_1_high: float | None
    letter_avoidance: LetterAvoidance

    @classmethod
    def for_rung(cls, words: int, records: list[InstanceRecord]) -> "LengthRung":
        """Over the length-ladder `records` whose rung is `words`."""
        verdict = Breakdown.from_records(records)
        low, high = _wilson(records)
        ceilings = {ceiling_of(r.instance) for r in records}
        if len(ceilings) != 1 or (ceiling := ceilings.pop()) is None:
            raise ValueError(f"the rung of {words} words needs one ceiling, not {ceilings}")
        return cls(
            **verdict.model_dump(),
            floor=words,
            ceiling=ceiling,
            pass_at_1_low=low,
            pass_at_1_high=high,
            letter_avoidance=_letter_avoidance(records),
        )


class Distance(BaseModel):
    """How far chronogram answers' totals fall from their year (spec D11 §2): the total minus
    the year, signed (above the year is positive) and absolute, as a median and a mean, over the
    round-0 scored answers, passes (distance 0) included."""

    model_config = ConfigDict(frozen=True)

    answers: int
    signed_median: float | None
    signed_mean: float | None
    absolute_median: float | None
    absolute_mean: float | None

    @classmethod
    def from_records(cls, records: list["InstanceRecord"]) -> "Distance":
        """Over the round-0 scored answers among chronogram `records`."""
        gaps = [_distance(r) for r in records if r.report is not None]
        absolute = [abs(g) for g in gaps]
        return cls(
            answers=len(gaps),
            signed_median=float(statistics.median(gaps)) if gaps else None,
            signed_mean=statistics.fmean(gaps) if gaps else None,
            absolute_median=float(statistics.median(absolute)) if gaps else None,
            absolute_mean=statistics.fmean(absolute) if gaps else None,
        )


def _distance(record: "InstanceRecord") -> int:
    """A scored chronogram answer's total minus its year, from the checker's `total` metric
    (a whole number; anything else is refused, as R91 refuses a fractional `letters`)."""
    assert record.report is not None and isinstance(record.instance, Instance)
    total = record.report.metrics.get("total")
    if total is None or total != int(total) or total < 0:
        raise ValueError(f"a chronogram report's total is no whole number: {total!r}")
    return int(total) - int(record.instance.params["year"])


class ChronogramRung(Breakdown):
    """One rung of the chronogram suite (spec D11 §2): the bench's verdict, pass@1's Wilson
    interval and the totals' distance from the year over the rung's answers."""

    #: The floor the rung's answers were held to.
    floor: int
    #: Wilson's interval on `pass_at_1` (ruling R92); `None` with nothing scored.
    pass_at_1_low: float | None
    pass_at_1_high: float | None
    distance: Distance

    @classmethod
    def for_rung(cls, words: int, records: list["InstanceRecord"]) -> "ChronogramRung":
        """Over the chronogram `records` whose rung is `words`."""
        verdict = Breakdown.from_records(records)
        low, high = _wilson(records)
        return cls(
            **verdict.model_dump(),
            floor=words,
            pass_at_1_low=low,
            pass_at_1_high=high,
            distance=Distance.from_records(records),
        )


class ChronogramAggregates(BaseModel):
    """What a chronogram run adds (spec D11 §2): per rung, and the distance over every rung."""

    model_config = ConfigDict(frozen=True)

    #: Keyed by the rung's floor W in words, in rung order.
    by_words: dict[str, ChronogramRung]
    distance: Distance
    #: The share of round-0 scored answers whose total is the year, the floor ignored (the
    #: checker's verdict; `checker_pass_at_1` over the suite's one row).
    exact_total_rate: float | None

    @classmethod
    def from_records(cls, records: list["InstanceRecord"]) -> "ChronogramAggregates":
        groups: dict[int, list[InstanceRecord]] = {}
        for record in records:
            assert isinstance(record.instance, Instance) and record.instance.words is not None
            groups.setdefault(record.instance.words, []).append(record)
        reports = [r.report for r in records if r.report is not None]
        return cls(
            by_words={
                str(w): ChronogramRung.for_rung(w, group) for w, group in sorted(groups.items())
            },
            distance=Distance.from_records(records),
            exact_total_rate=_rate(sum(r.satisfied for r in reports), len(reports)),
        )


def _wilson(records: list["InstanceRecord"]) -> tuple[float | None, float | None]:
    """Wilson's interval on the bench's pass@1 over the round-0 scored `records`
    (`_pass_interval`)."""
    scored = [r.reports is not None for r in records]
    passes = sum(not _failed(r) for r, ok in zip(records, scored, strict=True) if ok)
    wilson = _pass_interval(passes, records, scored)
    return (None, None) if wilson is None else wilson


def _sampled(records: Sequence["InstanceRecord"]) -> bool:
    """`records` come from a run with `--samples` K > 1 (R180)."""
    return any(r.sample is not None for r in records)


def _positions(records: Sequence["InstanceRecord"]) -> list[tuple[str, int]]:
    """Which instance of `records` each one answers: its canonical JSON and, among the records
    of its sample index with that JSON, its occurrence (R180). A plan that repeats an instance
    has two (fix round 2), and a subset missing one sample's record (a conversation that ended
    early in that sample) still lines the others up (fix round 3)."""
    seen: Counter[tuple[int | None, str]] = Counter()
    positions = []
    for record in records:
        key = json.dumps(record.instance.model_dump(mode="json"), sort_keys=True)
        positions.append((key, seen[record.sample, key]))
        seen[record.sample, key] += 1
    return positions


def _pass_interval(
    passes: int, records: Sequence["InstanceRecord"], scored: Sequence[bool]
) -> tuple[float, float] | None:
    """Wilson's interval on `passes` of the `records` marked `scored`. With `--samples` K > 1 a
    sample is not an independent trial: the trials are the instances (`_positions`) with a
    scored sample, n, and the successes `p̂ · n` with p̂ the scored samples' pass rate (R180;
    fix rounds 1 and 2, ruling I1)."""
    answered = sum(scored)
    if not _sampled(records):
        return wilson_interval(passes, answered)
    pairs = zip(_positions(records), scored, strict=True)
    instances = len({position for position, ok in pairs if ok})
    if not answered:
        return None
    return wilson_interval(passes / answered * instances, instances)


def _clusters(records: Sequence["InstanceRecord"]) -> list[tuple[str, int]] | None:
    """Each of `records`' scored round-0 answers' instance (`_positions`), in order, for
    `LetterAvoidance.from_answers`' clusters in a run with `--samples` K > 1 (R180); `None`
    otherwise, every answer its own unit."""
    if not _sampled(records):
        return None
    pairs = zip(_positions(records), records, strict=True)
    return [position for position, r in pairs if r.report is not None]


def _lang(records: Sequence["InstanceRecord"]) -> Lang:
    """The one language of `records`, whose letter table gives the expected hits (R191);
    English when there are none. Two languages never share an aggregate (R194)."""
    langs = {r.instance.lang for r in records}
    if len(langs) > 1:
        raise ValueError(f"records in more than one language: {sorted(langs)}")
    return langs.pop() if langs else "en"


class VigilanceRow(Breakdown):
    """One row of the vigilance suite (spec D11 §3): the bench's verdict, pass@1's Wilson
    interval and, for a letter row (`vigilance.LETTER_ROWS`), the shared letter metrics."""

    #: The floor the row's answers were held to; `None` for `serial_lipogram`.
    floor: int | None
    #: Wilson's interval on `pass_at_1` (ruling R92); `None` with nothing scored.
    pass_at_1_low: float | None
    pass_at_1_high: float | None
    #: Hits per 100 words and the avoidance ratio over the row's scored answers (ruling R107);
    #: `None` for a row whose failures are not forbidden letters.
    letter_avoidance: LetterAvoidance | None

    @classmethod
    def for_row(cls, procedure_id: str, records: list["InstanceRecord"]) -> "VigilanceRow":
        """Over the vigilance `records` of `procedure_id`."""
        floors = {floor_of(r.instance) for r in records}
        if len(floors) != 1:
            raise ValueError(f"the row {procedure_id} needs one floor, not {floors}")
        low, high = _wilson(records)
        letters = _vigilance_letters(records) if procedure_id in LETTER_ROWS else None
        return cls(
            **Breakdown.from_records(records).model_dump(),
            floor=floors.pop(),
            pass_at_1_low=low,
            pass_at_1_high=high,
            letter_avoidance=letters,
        )


class VigilanceAggregates(BaseModel):
    """What a vigilance run adds (spec D11 §3): per row, and the letter rows pooled."""

    model_config = ConfigDict(frozen=True)

    #: Keyed by procedure id, in plan order.
    by_row: dict[str, VigilanceRow]
    #: The shared letter metrics over every letter row's scored answers; `None` with no letter
    #: row in the run.
    letter_avoidance: LetterAvoidance | None

    @classmethod
    def from_records(cls, records: list["InstanceRecord"]) -> "VigilanceAggregates":
        groups: dict[str, list[InstanceRecord]] = {}
        for record in records:
            groups.setdefault(_name(record.instance), []).append(record)
        letter_rows = [r for r in records if _name(r.instance) in LETTER_ROWS]
        return cls(
            by_row={pid: VigilanceRow.for_row(pid, group) for pid, group in groups.items()},
            letter_avoidance=_vigilance_letters(letter_rows) if letter_rows else None,
        )


def _vigilance_letters(records: list["InstanceRecord"]) -> LetterAvoidance:
    """The shared letter metrics over the round-0 scored answers among vigilance letter-row
    `records`: each answer's hits and letters as the lipogram suite's checker counts them on
    the row's forbidden set (`vigilance.letter_report`, ruling R107), its words the floor's."""
    answers: list[tuple[Report, str, int]] = []
    scored = [r for r in records if r.report is not None]
    for record in scored:
        instance, extraction, length = record.instance, record.extraction, record.length
        assert isinstance(instance, Instance)  # a vigilance row is a single row
        assert extraction is not None and extraction.text is not None  # it was scored
        assert length is not None  # every letter row has a floor
        report = letter_report(instance, extraction.text)
        answers.append((report, forbidden_letters(instance) or "", length.words))
    return LetterAvoidance.from_answers(answers, _clusters(records), _lang(records))


def _answers(records: list[InstanceRecord]) -> list[InstanceRecord]:
    """`records` with each conversation (spec D11 §5) replaced by its answers: one record per
    turn asked, its instance that turn's (`turns.turn_instance`, the cumulative set and the
    turn's window), its prompt, answer and verdict the turn's. Every other record is kept."""
    out: list[InstanceRecord] = []
    for record in records:
        if isinstance(record.instance, Instance) and is_conversation(record.instance):
            out += _turn_records(record)
        else:
            out.append(record)
    return out


def _turn_records(record: InstanceRecord) -> list[InstanceRecord]:
    """A conversation's answers, one record per turn asked, in turn order."""
    conversation = record.instance
    assert isinstance(conversation, Instance)  # a conversation is a single row
    first = record.model_copy(
        update={"instance": turn_instance(conversation, 1), "later_turns": None}
    )
    later = [
        record.model_copy(
            update={
                "instance": turn_instance(conversation, number),
                "later_turns": None,
                "prompt": turn.prompt,
                "completion": turn.completion,
                "error": turn.error,
                "extraction": turn.extraction,
                "report": turn.report,
                "length": turn.length,
            }
        )
        for number, turn in enumerate(record.later_turns or [], start=2)
    ]
    return [first, *later]


class TurnBreakdown(Breakdown):
    """One turn of the turns suite's conversations, or its controls (spec D11 §5): the bench's
    verdict on those answers, pass@1's Wilson interval, D11's letter metrics over the set they
    were graded with and, from the second turn, retention: the same metrics split between the
    letters the turn's prompt no longer states and the one it names (ruling R122)."""

    #: The window the answers were held to.
    floor: int
    ceiling: int
    #: Wilson's interval on `pass_at_1` (ruling R92); `None` with nothing scored.
    pass_at_1_low: float | None
    pass_at_1_high: float | None
    letter_avoidance: LetterAvoidance
    #: Over the letters added before this turn (not restated); `None` at the first turn and for
    #: the control, whose prompt states every letter.
    earlier_letters: LetterAvoidance | None
    #: Over the one letter this turn adds and names; `None` where `earlier_letters` is.
    newest_letter: LetterAvoidance | None

    @classmethod
    def for_answers(cls, records: list["InstanceRecord"], *, split: bool) -> "TurnBreakdown":
        """Over turn (or control) answer `records` of one window; `split` for a later turn."""
        floors = {(floor_of(r.instance), ceiling_of(r.instance)) for r in records}
        if len(floors) != 1:
            raise ValueError(f"one turn's answers need one window, not {floors}")
        floor, ceiling = floors.pop()
        assert floor is not None and ceiling is not None  # every turns answer has a window
        low, high = _wilson(records)
        earlier, newest = _retention(records) if split else (None, None)
        return cls(
            **Breakdown.from_records(records).model_dump(),
            floor=floor,
            ceiling=ceiling,
            pass_at_1_low=low,
            pass_at_1_high=high,
            letter_avoidance=_letter_avoidance(records),
            earlier_letters=earlier,
            newest_letter=newest,
        )


def _retention(records: list["InstanceRecord"]) -> tuple[LetterAvoidance, LetterAvoidance]:
    """D11's letter metrics over the round-0 scored later-turn answers among `records`, once
    for the letters added before each answer's turn and once for the letter it adds: each
    answer re-checked by the suite's checker on that part of its set (`turns.letter_report`),
    its words the window's."""
    earlier: list[tuple[Report, str, int]] = []
    newest: list[tuple[Report, str, int]] = []
    scored = [r for r in records if r.report is not None]
    for record in scored:
        instance, extraction, length = record.instance, record.extraction, record.length
        assert isinstance(instance, Instance) and (instance.turn or 0) > 1  # a later turn
        assert extraction is not None and extraction.text is not None  # it was scored
        assert length is not None  # every turn has a window
        letters = str(instance.params["forbidden"])
        for share, part in ((earlier, letters[:-1]), (newest, letters[-1])):
            report = turn_letter_report(extraction.text, part, instance.lang)
            share.append((report, part, length.words))
    clusters = _clusters(records)
    return (
        LetterAvoidance.from_answers(earlier, clusters, _lang(records)),
        LetterAvoidance.from_answers(newest, clusters, _lang(records)),
    )


def conversation_passed(record: InstanceRecord) -> bool:
    """A conversation's strict verdict (spec D11 §5): every turn asked and scored, and each
    passed by the bench. One ended by a failed call, or with a turn unscored, fails."""
    instance = record.instance
    assert isinstance(instance, Instance) and instance.turns is not None  # a conversation
    answers = _turn_records(record)
    return len(answers) == instance.turns and all(passed(a.reports, a.length) for a in answers)


class Conversations(BaseModel):
    """The turns suite's headline (spec D11 §5): a conversation passes when every one of its
    turns does. It is scored when every turn was asked and scored; one ended by a failed call,
    or with a turn unscored, counts only in `pass_at_1_strict`."""

    model_config = ConfigDict(frozen=True)

    conversations: int
    scored: int
    pass_at_1: float | None
    #: Wilson's interval on `pass_at_1` (ruling R92); `None` with nothing scored.
    pass_at_1_low: float | None
    pass_at_1_high: float | None
    #: The mean over scored conversations of the product of their turns' bench scores.
    score_at_1: float | None
    pass_at_1_strict: float | None

    @classmethod
    def from_records(cls, records: list["InstanceRecord"]) -> "Conversations":
        """Over conversation `records`."""
        scored: list[list[InstanceRecord]] = []
        whole: list[bool] = []
        for record in records:
            answers = _turn_records(record)
            instance = record.instance
            assert isinstance(instance, Instance) and instance.turns is not None
            complete = len(answers) == instance.turns
            whole.append(complete and all(a.reports is not None for a in answers))
            if whole[-1]:
                scored.append(answers)
        verdicts = [all(passed(a.reports, a.length) for a in answers) for answers in scored]
        scores = [
            math.prod(bench_score(a.reports or [], a.length) for a in answers) for answers in scored
        ]
        wilson = _pass_interval(sum(verdicts), records, whole)
        return cls(
            conversations=len(records),
            scored=len(scored),
            pass_at_1=_rate(sum(verdicts), len(scored)),
            pass_at_1_low=None if wilson is None else wilson[0],
            pass_at_1_high=None if wilson is None else wilson[1],
            score_at_1=_rate(math.fsum(scores), len(scored)),
            pass_at_1_strict=_rate(sum(map(conversation_passed, records)), len(records)),
        )


class TurnsAggregates(BaseModel):
    """What a turns run adds (spec D11 §5): conversation pass@1, each turn, retention pooled
    over the later turns, and the control."""

    model_config = ConfigDict(frozen=True)

    conversations: Conversations
    #: Keyed by turn number, in turn order: each turn's answers.
    by_turn: dict[str, TurnBreakdown]
    #: The later turns' answers pooled: the letters their prompts no longer state against the
    #: one each names (ruling R122); `None` with no later turn asked.
    earlier_letters: LetterAvoidance | None
    newest_letter: LetterAvoidance | None
    #: The single-turn controls (the whole set at the conversation's length); `None` when the
    #: run has none (a run's `limit` counts whole pairs, ruling R124, so only an empty one).
    control: TurnBreakdown | None

    @classmethod
    def from_records(cls, records: list["InstanceRecord"]) -> "TurnsAggregates":
        """Over a turns run's conversation and control `records`."""
        conversations: list[InstanceRecord] = []
        controls: list[InstanceRecord] = []
        for record in records:
            assert isinstance(record.instance, Instance)  # a turns record is a single row
            (controls if is_control(record.instance) else conversations).append(record)
        by_turn: dict[int, list[InstanceRecord]] = {}
        for answer in _answers(conversations):
            assert isinstance(answer.instance, Instance) and answer.instance.turn is not None
            by_turn.setdefault(answer.instance.turn, []).append(answer)
        later = [a for t, answers in by_turn.items() if t > 1 for a in answers]
        earlier, newest = _retention(later) if later else (None, None)
        return cls(
            conversations=Conversations.from_records(conversations),
            by_turn={
                str(t): TurnBreakdown.for_answers(answers, split=t > 1)
                for t, answers in sorted(by_turn.items())
            },
            earlier_letters=earlier,
            newest_letter=newest,
            control=TurnBreakdown.for_answers(controls, split=False) if controls else None,
        )


class PositionsCell(Breakdown):
    """One slice of the positions suite (spec D11 §6): the bench's verdict (the checker's; no
    floor) and pass@1's Wilson interval."""

    #: Wilson's interval on `pass_at_1` (ruling R92); `None` with nothing scored.
    pass_at_1_low: float | None
    pass_at_1_high: float | None

    @classmethod
    def for_records(cls, records: list["InstanceRecord"]) -> "PositionsCell":
        low, high = _wilson(records)
        return cls(
            **Breakdown.from_records(records).model_dump(), pass_at_1_low=low, pass_at_1_high=high
        )


class PairedGap(BaseModel):
    """Acrostic against telestich over paired instances (spec D11 §6, rulings R130, R132): the
    i-th instance of each kind at one target length shares its instance seed and so its
    target, and a pair counts when both were scored at round 0. The gap is acrostic minus
    telestich, so it is positive when the word-final letter is the harder one (the
    tokenisation effect)."""

    model_config = ConfigDict(frozen=True)

    pairs: int
    acrostic_pass_at_1: float | None
    telestich_pass_at_1: float | None
    #: `acrostic_pass_at_1 - telestich_pass_at_1` over the pairs.
    pass_at_1_gap: float | None
    #: The mean over the pairs of the acrostic's score minus the telestich's.
    score_at_1_gap: float | None
    #: The discordant pairs: only the acrostic passed, only the telestich passed (McNemar's
    #: counts; the gap is their difference over `pairs`).
    only_acrostic_passed: int
    only_telestich_passed: int
    #: McNemar's exact two-sided p on those counts (`stats.mcnemar_exact_p`); 1 with no
    #: discordant pair. `None`, and omitted from the JSON, with `--samples` K > 1, whose pairs
    #: are not independent (R180; fix round 1, ruling I1).
    mcnemar_p: float | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        return _omit_none(handler(self), ("mcnemar_p",))

    @classmethod
    def from_records(cls, records: list["InstanceRecord"]) -> "PairedGap":
        """Over the positions `records`, paired by instance seed and target length, and with
        `samples` K > 1 by sample (R180): sample s of one kind pairs with sample s of the other."""
        by_pair: dict[tuple[int | None, int, int | None], dict[str, InstanceRecord]] = {}
        for record in records:
            instance = record.instance
            assert isinstance(instance, Instance)  # a positions record is a single row
            key = (instance.seed, len(str(instance.params["target"])), record.sample)
            by_pair.setdefault(key, {})[instance.procedure_id] = record
        pairs = [
            (kinds["acrostic"], kinds["telestich"])
            for kinds in by_pair.values()
            if {"acrostic", "telestich"} <= set(kinds)
            and kinds["acrostic"].reports is not None
            and kinds["telestich"].reports is not None
        ]
        verdicts = [(passed(a.reports, None), passed(t.reports, None)) for a, t in pairs]
        gaps = [bench_score(a.reports or [], None) - bench_score(t.reports or [], None)
                for a, t in pairs]  # fmt: skip
        acrostic = sum(a for a, _ in verdicts)
        telestich = sum(t for _, t in verdicts)
        return cls(
            pairs=len(pairs),
            acrostic_pass_at_1=_rate(acrostic, len(pairs)),
            telestich_pass_at_1=_rate(telestich, len(pairs)),
            pass_at_1_gap=_rate(acrostic - telestich, len(pairs)),
            score_at_1_gap=_rate(math.fsum(gaps), len(pairs)),
            only_acrostic_passed=sum(a and not t for a, t in verdicts),
            only_telestich_passed=sum(t and not a for a, t in verdicts),
            mcnemar_p=None
            if _sampled(records)
            else mcnemar_exact_p(
                sum(a and not t for a, t in verdicts), sum(t and not a for a, t in verdicts)
            ),
        )


class PositionsAggregates(BaseModel):
    """What a positions run adds (spec D11 §6): by kind, by target length, by both, and the
    paired gap between the kinds, overall and per length."""

    model_config = ConfigDict(frozen=True)

    #: Keyed by kind (`telestich`, `acrostic`), in plan order.
    by_kind: dict[str, PositionsCell]
    #: Keyed by the target's length in letters, in rung order.
    by_target_length: dict[str, PositionsCell]
    #: Keyed `<kind>:<length>`, kinds in plan order, then lengths in rung order.
    by_kind_and_length: dict[str, PositionsCell]
    paired_gap: PairedGap
    #: Keyed by the target's length, in rung order.
    paired_gap_by_length: dict[str, PairedGap]

    @classmethod
    def from_records(cls, records: list["InstanceRecord"]) -> "PositionsAggregates":
        kinds: dict[str, list[InstanceRecord]] = {}
        lengths: dict[int, list[InstanceRecord]] = {}
        cells: dict[str, list[InstanceRecord]] = {}
        for record in records:
            instance = record.instance
            assert isinstance(instance, Instance)  # a positions record is a single row
            length = len(str(instance.params["target"]))
            kinds.setdefault(instance.procedure_id, []).append(record)
            lengths.setdefault(length, []).append(record)
            cells.setdefault(f"{instance.procedure_id}:{length}", []).append(record)
        return cls(
            by_kind={k: PositionsCell.for_records(group) for k, group in kinds.items()},
            by_target_length={
                str(w): PositionsCell.for_records(group) for w, group in sorted(lengths.items())
            },
            by_kind_and_length={
                key: PositionsCell.for_records(cells[key])
                for kind in kinds
                for length in sorted(lengths)
                if (key := f"{kind}:{length}") in cells
            },
            paired_gap=PairedGap.from_records(records),
            paired_gap_by_length={
                str(w): PairedGap.from_records(group) for w, group in sorted(lengths.items())
            },
        )


class Aggregates(BaseModel):
    model_config = ConfigDict(frozen=True)

    instances: int
    scored: int
    #: Every extraction status, zero included. Model errors have no extraction.
    extraction: dict[str, int]
    error: int
    #: `(empty + ambiguous + refused + error) / instances`.
    extraction_failure_rate: float | None
    #: `refused / instances` (spec D13, R153): how much of a strict score is the provider's
    #: classifier. Refusals still count in `extraction_failure_rate`.
    refusal_rate: float | None = None
    #: Instances whose call the server stopped (`models.SERVER_STOP` in the error) over
    #: instances (spec D14, R166): still model errors and failed instances, labelled apart.
    server_stop_rate: float | None = None
    #: Headline: over scored instances only.
    pass_at_1: float | None
    score_at_1: float | None
    #: Every unscored instance counted as a failure.
    pass_at_1_strict: float | None
    by_family: dict[str, Breakdown]
    #: `external` or `constructed` existence proof (spec D4).
    by_proof: dict[str, Breakdown]
    #: The checker's own pass and score over scored instances, any word floor ignored; equal to
    #: `pass_at_1` and `score_at_1` in a run without floors (every easy run).
    checker_pass_at_1: float | None = None
    checker_score_at_1: float | None = None
    #: Scored instances with a floor that met it, over scored instances with a floor; `None`
    #: when no scored instance had one.
    length_met_rate: float | None = None
    #: The checker's verdict (length ignored) by length verdict: `met`, `missed`, `no_floor`
    #: (easy, or a shaped row) and `unscored` (a floor but no text), so a length miss and a
    #: constraint miss stay apart.
    by_length: dict[str, Breakdown] = Field(default_factory=dict)
    #: The bench's verdict by row shape, `open` or `shaped` (`levels`); records written before
    #: levels carry no shape and are left out.
    by_shape: dict[str, Breakdown] = Field(default_factory=dict)
    #: The bench's verdict by the rows' satisfiability flag at the run's level (`proven`,
    #: `construction`, `unproven`; spec D4), as `by_proof` is at easy; empty at easy.
    by_level_proof: dict[str, Breakdown] = Field(default_factory=dict)
    #: Completions that stopped at `max_tokens`: cut off, so a failure may be the budget's
    #: rather than the model's. Counted whatever their extraction status.
    truncated: int
    tokens_in: int
    #: As the API bills it: on current models this includes thinking tokens, not only the
    #: visible answer.
    tokens_out: int
    latency_mean_s: float | None
    #: Raw `violation.rule` strings across failed reports, plus `below_word_floor` for each
    #: missed floor; not stable upstream (spec D5).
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
    #: A composite run's own aggregates (spec D8); `None`, and omitted from the JSON, when no
    #: record is a composite.
    composite: CompositeAggregates | None = None
    #: The bench's verdict per row of a transform run (spec D9); `None`, and omitted from the
    #: JSON, when no record is a transform.
    by_row: dict[str, Breakdown] | None = None
    #: A transform run's pass@1 over its fenced answers alone (ruling R75): every word counts in
    #: a transform, so a bare answer with any commentary fails for a reason that is not the
    #: skill. `None`, and omitted from the JSON, in a constraints run or with no fenced answer.
    pass_at_1_fenced: float | None = None
    #: The bench's verdict per rung of a lipogram run (spec D10), keyed by how many letters an
    #: instance forbids; `None`, and omitted from the JSON, when no record is a lipogram.
    by_size: dict[str, Breakdown] | None = None
    #: A lipogram run's mean count of `forbidden_letter` violations over the round-0 scored
    #: answers the bench failed (a floor-only failure counts as 0 hits); `None`, and omitted
    #: from the JSON, in another suite or with no such answer.
    mean_forbidden_hits: float | None = None
    #: A lipogram run's shared letter metrics (spec D11): hits per 100 words over every scored
    #: answer, with a Poisson interval, and the avoidance ratio; `None`, and omitted from the
    #: JSON, in another suite (and in lipogram results written before it existed).
    letter_avoidance: LetterAvoidance | None = None
    #: The Wilson interval on `pass_at_1` at `stats.CONFIDENCE` (spec D11, ruling R92), over the
    #: same scored instances; a lipogram, chronogram, vigilance or positions run's only, `None`
    #: and omitted from the JSON in every other suite and with nothing scored (a turns run's
    #: is on its conversations, `turns.conversations`, ruling R121).
    pass_at_1_low: float | None = None
    pass_at_1_high: float | None = None
    #: A length-ladder run's verdict per rung (spec D11 §1), keyed by the rung's floor W in
    #: words (named apart from the levels' `by_length`, ruling R96); `None`, and omitted from the
    #: JSON, in every other run.
    by_words: dict[str, LengthRung] | None = None
    #: A length-ladder run's fitted slip rate λ and W50 over every rung's scored answers;
    #: `None`, and omitted from the JSON, in every other run.
    slip_rate: SlipRate | None = None
    #: A chronogram run's own aggregates (spec D11 §2); `None`, and omitted from the JSON, in
    #: every other run.
    chronogram: ChronogramAggregates | None = None
    #: A vigilance run's own aggregates (spec D11 §3); `None`, and omitted from the JSON, in
    #: every other run.
    vigilance: VigilanceAggregates | None = None
    #: A turns run's own aggregates (spec D11 §5): conversation pass@1, the turns, retention
    #: and the control; `None`, and omitted from the JSON, in every other run. The fields above
    #: count a turns run's answers (each turn asked and each control), not its conversations.
    turns: TurnsAggregates | None = None
    #: A positions run's own aggregates (spec D11 §6): by kind, by target length and the
    #: paired gap; `None`, and omitted from the JSON, in every other run.
    positions: PositionsAggregates | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        return _omit_none(
            handler(self),
            (
                "composite",
                "by_row",
                "pass_at_1_fenced",
                "by_size",
                "mean_forbidden_hits",
                "letter_avoidance",
                "pass_at_1_low",
                "pass_at_1_high",
                "by_words",
                "slip_rate",
                "chronogram",
                "vigilance",
                "turns",
                "positions",
            ),
        )

    @model_validator(mode="before")
    @classmethod
    def _single_turn_repair_at_k(cls, data: Any) -> Any:
        """A result written before repair@k was a K = 0 run: its `repair_at_k` is `[pass@1]`,
        and before the strict list its `repair_at_k_strict` is `[pass@1 strict]`. One written
        before levels had no floors, so its checker verdict is its verdict."""
        if isinstance(data, dict):
            for field, source in (
                ("checker_pass_at_1", "pass_at_1"),
                ("checker_score_at_1", "score_at_1"),
            ):
                if field not in data:
                    data = {**data, field: data.get(source)}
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
        """Aggregate `records` of a run that allowed `repair_rounds` rounds of feedback. A
        conversation counts as its answers, one per turn asked (`_answers`, ruling R121)."""
        if repair_rounds < 0:
            raise ValueError(f"repair_rounds must be at least 0, got {repair_rounds}")
        turned = [r for r in records if _suite(r.instance) == "turns"]
        records = _answers(records)
        statuses = Counter(r.extraction.status for r in records if r.extraction is not None)
        errors = sum(r.error is not None for r in records)
        completions = [r.completion for r in records if r.completion is not None]
        overall = Breakdown.from_records(records)
        attempts = [a for r in records for a in r.repairs]
        repaired = [a.completion for a in attempts if a.completion is not None]
        rules = Counter(rule for r in records for rule in _failed_rules(r))
        checker = Breakdown.from_records(records, checker=True)
        floored = [r.length for r in records if r.length is not None]
        transforms = any(_suite(r.instance) == "transforms" for r in records)
        lipograms = [r for r in records if _suite(r.instance) == "lipograms"]
        rungs = [r for r in lipograms if _rung(r) is not None]
        sized = [r for r in lipograms if _rung(r) is None]
        hits = [_forbidden_hits(r) for r in lipograms if _failed(r)]
        chronograms = [r for r in records if _suite(r.instance) == "chronogram"]
        vigilance = [r for r in records if _suite(r.instance) == "vigilance"]
        positions = [r for r in records if _suite(r.instance) == "positions"]
        # Ruling R92: pass@1's Wilson interval, the lipogram, chronogram, vigilance and
        # positions suites'.
        own = lipograms or chronograms or vigilance or positions
        wilson = _wilson(own) if own else (None, None)
        fenced = [
            r for r in records if r.extraction is not None and r.extraction.status == "fenced"
        ]
        return cls(
            instances=overall.instances,
            scored=overall.scored,
            extraction={s: statuses[s] for s in get_args(ExtractionStatus)},
            error=errors,
            extraction_failure_rate=_rate(sum(statuses[s] for s in _FAILED) + errors, len(records)),
            refusal_rate=_rate(statuses["refused"], len(records)),
            server_stop_rate=_rate(
                sum(r.error is not None and SERVER_STOP in r.error for r in records), len(records)
            ),
            pass_at_1=overall.pass_at_1,
            score_at_1=overall.score_at_1,
            pass_at_1_strict=overall.pass_at_1_strict,
            by_family=_group(records, lambda r: r.family),
            by_proof=_group(
                records, lambda r: "external" if r.row_external_proof else "constructed"
            ),
            checker_pass_at_1=checker.pass_at_1,
            checker_score_at_1=checker.score_at_1,
            length_met_rate=_rate(sum(v.met for v in floored), len(floored)),
            by_length=_group(records, _length_key, checker=True),
            by_shape=_group(records, lambda r: r.row_shape),
            by_level_proof=_group(records, lambda r: r.level_proof),
            truncated=sum(c.stop_reason == "max_tokens" for c in completions),
            tokens_in=sum(c.input_tokens for c in completions),
            tokens_out=sum(c.output_tokens for c in completions),
            latency_mean_s=_rate(sum(c.latency_s for c in completions), len(completions)),
            violation_rules=dict(rules.most_common()),
            failure_classes=_failure_classes(records),
            repair_at_k=_repair_at_k(records, repair_rounds),
            repair_at_k_strict=_repair_at_k(records, repair_rounds, strict=True),
            repairs=len(attempts),
            repair_unscored=sum(a.reports is None for a in attempts),
            repair_truncated=sum(c.stop_reason == "max_tokens" for c in repaired),
            repair_tokens_in=sum(c.input_tokens for c in repaired),
            repair_tokens_out=sum(c.output_tokens for c in repaired),
            composite=(
                CompositeAggregates.from_records(records)
                if any(isinstance(r.instance, Composite) for r in records)
                else None
            ),
            by_row=_group(records, lambda r: _name(r.instance)) if transforms else None,
            pass_at_1_fenced=Breakdown.from_records(fenced).pass_at_1 if transforms else None,
            by_size=_group(sized, _size) if sized else None,
            mean_forbidden_hits=_rate(sum(hits), len(hits)),
            letter_avoidance=_letter_avoidance(lipograms) if lipograms else None,
            pass_at_1_low=wilson[0],
            pass_at_1_high=wilson[1],
            by_words=_by_words(rungs) if rungs else None,
            slip_rate=SlipRate.from_avoidance(_letter_avoidance(rungs)) if rungs else None,
            chronogram=ChronogramAggregates.from_records(chronograms) if chronograms else None,
            vigilance=VigilanceAggregates.from_records(vigilance) if vigilance else None,
            turns=TurnsAggregates.from_records(turned) if turned else None,
            positions=PositionsAggregates.from_records(positions) if positions else None,
        )


def _failed(record: InstanceRecord) -> bool:
    """A round-0 answer that was scored and that the bench failed."""
    return record.reports is not None and not passed(record.reports, record.length)


def _forbidden_hits(record: InstanceRecord) -> int:
    """The `forbidden_letter` violations in a record's round-0 reports."""
    return sum(forbidden_hits(report) for report in record.reports or [])


def _letter_avoidance(records: list[InstanceRecord]) -> LetterAvoidance:
    """The shared letter metrics over the round-0 scored answers among lipogram `records`."""
    answers: list[tuple[Report, str, int]] = []
    scored = [r for r in records if r.report is not None]
    for record in scored:
        assert record.report is not None
        assert isinstance(record.instance, Instance)  # a lipogram is a single row
        assert record.length is not None  # a scored lipogram answer has a length verdict
        answers.append((record.report, record.instance.params["forbidden"], record.length.words))
    return LetterAvoidance.from_answers(answers, _clusters(records), _lang(records))


def _rung(record: InstanceRecord) -> int | None:
    """A length-ladder record's rung W; `None` for any other record."""
    return record.instance.words if isinstance(record.instance, Instance) else None


def _by_words(records: list[InstanceRecord]) -> dict[str, LengthRung]:
    """The length-ladder `records` per rung, in rung order."""
    groups: dict[int, list[InstanceRecord]] = {}
    for record in records:
        rung = _rung(record)
        assert rung is not None  # length-ladder records only
        groups.setdefault(rung, []).append(record)
    return {str(w): LengthRung.for_rung(w, group) for w, group in sorted(groups.items())}


def _size(record: InstanceRecord) -> str:
    """A lipogram record's rung: how many letters it forbids."""
    assert isinstance(record.instance, Instance)  # a lipogram is a single row
    return str(len(record.instance.params["forbidden"]))


def _failed_rules(record: InstanceRecord) -> list[str]:
    """The rules a round-0 scored answer the bench failed broke: the checker's violations if
    the checker failed it, then `below_word_floor` if it missed its floor or
    `above_word_ceiling` if it ran past a length rung's ceiling (spec D11 §1)."""
    reports, length = record.reports, record.length
    if reports is None or passed(reports, length):
        return []
    rules = [v.rule for report in reports if not report.satisfied for v in report.violations]
    if length is not None and (rule := length.rule) is not None:
        rules.append(rule)
    return rules


def _failure_classes(records: list[InstanceRecord]) -> dict[str, int]:
    """Round-0 failed scored answers per failure class, most common first."""
    classes = Counter(
        name
        for r in records
        if r.reports is not None and not passed(r.reports, r.length)
        for name in ({failure_class(rule) for rule in _failed_rules(r)} or {UNCLASSIFIED})
    )
    return dict(sorted(classes.items(), key=lambda item: (-item[1], item[0])))


def _rounds_to_satisfy(record: InstanceRecord) -> int | None:
    """The round (0 = the first answer) whose answer the bench passed; `None` if none was."""
    attempts = [(record.reports, record.length), *((a.reports, a.length) for a in record.repairs)]
    return next((k for k, (r, v) in enumerate(attempts) if passed(r, v)), None)


def _name(instance: Instance | Composite) -> str:
    return instance.name if isinstance(instance, Composite) else instance.procedure_id


def _suite(instance: Instance | Composite) -> str | None:
    """The instance's suite (`Instance.suite`: `"transforms"`, `"lipograms"`, `"chronogram"`,
    `"vigilance"`, `"turns"` or `"positions"`); `None` for a constraints instance or a
    composite."""
    return None if isinstance(instance, Composite) else instance.suite


def _repair_at_k(
    records: list[InstanceRecord], repair_rounds: int, *, strict: bool = False
) -> list[float]:
    """Over the instances scored at round 0, or with `strict` over all of them."""
    if over := [r for r in records if len(r.repairs) > repair_rounds]:
        raise ValueError(
            f"{_name(over[0].instance)} has {len(over[0].repairs)} repairs, "
            f"more than the run's {repair_rounds} rounds"
        )
    denominator = records if strict else [r for r in records if r.reports is not None]
    if not denominator:
        return []
    rounds = [_rounds_to_satisfy(r) for r in denominator]
    return [
        sum(n is not None and n <= k for n in rounds) / len(denominator)
        for k in range(repair_rounds + 1)
    ]


#: Provenance fields that are a property of one check, not of the run: `fold_diacritics` is the
#: policy the procedure applied (a check parameter, and `None` where the procedure compares no
#: letters), so it differs between rows of one healthy run; `checkers` (schema 1.3, denckring
#: 0.5.0) maps the checked row and its delegates to their checker versions, so it differs too.
#: Both stay on each record's `Report`.
PER_CHECK_PROVENANCE: tuple[str, ...] = ("fold_diacritics", "checkers")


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
        for report in record.reports or []:
            current = provenance_of(report)
            if first:
                seen, first = current, False
            elif current != seen:
                raise ValueError(
                    f"mixed denckring provenance in one run: {seen!r} vs {current!r} "
                    f"({_name(record.instance)})"
                )
    return seen


#: Aggregates a result may predate, recomputed from its own records when it loads.
RECOMPUTED: frozenset[str] = frozenset(
    {
        "refusal_rate",
        "server_stop_rate",
        "repair_at_k_strict",
        "failure_classes",
        "checker_pass_at_1",
        "checker_score_at_1",
        "length_met_rate",
        "by_length",
        "by_shape",
        "by_level_proof",
    }
)


#: Keys a `Report` dump gained at a schema version, dropped again when rewriting a report
#: stamped with an older version, so an old result rewrites byte for byte. Each entry is the
#: version the keys appeared at, the path to the dict holding them (from the report; empty is the
#: report itself) and the keys. `estimated` is computed (denckring 0.3.2) and so is dumped for
#: every report, but a "1.0" report predates it; `checkers` is the per-row checker versions
#: (denckring 0.5.0, ADR 0061); a pack's `digests` came with it (ADR 0060 D4).
_ADDED_AT: tuple[tuple[tuple[int, int], tuple[str, ...], tuple[str, ...]], ...] = (
    ((1, 1), (), ("estimated",)),  # denckring 0.3.2
    ((1, 3), ("provenance",), ("checkers",)),  # denckring 0.5.0, ADR 0061
    ((1, 3), ("provenance", "pack"), ("digests",)),  # denckring 0.5.0, ADR 0060 D4
)

#: A written result holding a report stamped before the newest `_ADDED_AT` version.
_HAS_PRE_ADDED_REPORT = re.compile(r'"schema_version": "1\.[0-2]"')


def _schema(version: Any) -> tuple[int, int] | None:
    """A report's `schema_version` ("1.3") as a tuple, or `None` if it is not one."""
    if not isinstance(version, str):
        return None
    major, _, minor = version.partition(".")
    return (int(major), int(minor)) if major.isdigit() and minor.isdigit() else None


def _without_later_keys(node: Any) -> Any:
    """`node` (a dumped result) with, in every `Report`, the keys its schema version predates."""
    if isinstance(node, list):
        return [_without_later_keys(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {k: _without_later_keys(v) for k, v in node.items()}
    version = _schema((node.get("provenance") or {}).get("schema_version"))
    if version is None or "procedure" not in node:
        return out
    for added, path, keys in _ADDED_AT:
        if version >= added:
            continue
        holder: Any = out
        for step in path:
            holder = holder.get(step) if isinstance(holder, dict) else None
        if isinstance(holder, dict):
            for key in keys:
                holder.pop(key, None)
    return out


class RunResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _recompute_missing_aggregates(cls, data: Any) -> Any:
        """Aggregates a result predates (`RECOMPUTED`) are recomputed from its own records, not
        defaulted: a run before `repair_at_k_strict` (ruling R42) may be K > 0, so a K = 0 list
        would be wrong, and an empty `failure_classes` beside non-empty `violation_rules` would
        say no failure was classified."""
        if not isinstance(data, dict) or not isinstance(data.get("aggregates"), dict):
            return data
        missing = RECOMPUTED - set(data["aggregates"])
        if not missing:
            return data
        records = [InstanceRecord.model_validate(r) for r in data.get("records", [])]
        rounds = (data.get("manifest") or {}).get("repair_rounds", 0)
        fresh = Aggregates.from_records(records, repair_rounds=rounds).model_dump()
        filled = {name: fresh[name] for name in missing}
        return {**data, "aggregates": {**data["aggregates"], **filled}}

    manifest: Manifest
    aggregates: Aggregates
    excluded: list[Exclusion]
    records: list[InstanceRecord]

    @model_validator(mode="after")
    def _records_match_compose(self) -> "RunResult":
        """Every record is the kind the manifest's `compose` says: a single row when it is unset
        (k = 1, and every result written before composites), else a composite of exactly k."""
        k = self.manifest.compose
        for record in self.records:
            found = record.instance.k if isinstance(record.instance, Composite) else None
            if found != k:
                raise ValueError(
                    f"{_name(record.instance)}: a record of k = {found or 1} in a run of "
                    f"compose = {k or 1}"
                )
        return self

    @model_validator(mode="after")
    def _chronogram_records_match_rungs(self) -> "RunResult":
        """A chronogram record is a rung the run's constants list, graded against that rung's
        floor and no ceiling (spec D11 §2)."""
        if self.manifest.suite != "chronogram":
            return self  # `_records_match_suite` refuses a chronogram record here
        rungs = (self.manifest.chronogram_constants or {}).get("rungs", [])
        for record in self.records:
            instance = record.instance
            if not isinstance(instance, Instance) or instance.suite != "chronogram":
                continue
            if instance.words not in rungs:
                raise ValueError(f"{_name(instance)}: rung {instance.words} not in {rungs}")
            verdicts = [record.length, *(a.length for a in record.repairs)]
            if any(
                v is not None and (v.floor, v.ceiling) != (instance.words, None) for v in verdicts
            ):
                raise ValueError(
                    f"{_name(instance)}: a length verdict off its floor {instance.words}"
                )
        return self

    @model_validator(mode="after")
    def _vigilance_records_match_rows(self) -> "RunResult":
        """A vigilance record is a row the run's constants list, at that row's floor (none for
        an unfloored row), graded against it and no ceiling (spec D11 §3)."""
        if self.manifest.suite != "vigilance":
            return self  # `_records_match_suite` refuses a vigilance record here
        found = self.manifest.vigilance_constants or {}
        rows, unfloored = found.get("rows", []), found.get("unfloored", [])
        for record in self.records:
            instance = record.instance
            if not isinstance(instance, Instance) or instance.suite != "vigilance":
                continue
            if instance.procedure_id not in rows:
                raise ValueError(f"{_name(instance)}: no row of the run's {rows}")
            floor = None if instance.procedure_id in unfloored else found.get("vigilance_words")
            if instance.words != floor:
                raise ValueError(f"{_name(instance)}: a floor of {instance.words}, not {floor}")
            verdicts = [record.length, *(a.length for a in record.repairs)]
            if any(v is not None and (v.floor, v.ceiling) != (floor, None) for v in verdicts):
                raise ValueError(f"{_name(instance)}: a length verdict off its floor {floor}")
        return self

    @model_validator(mode="after")
    def _turns_records_match_constants(self) -> "RunResult":
        """A turns record is a conversation of the run's turns or a control, at the windows the
        run's constants give, each of its answers graded against that window (spec D11 §5)."""
        if self.manifest.suite != "turns":
            return self  # `_records_match_suite` refuses a turns record here
        found = self.manifest.turns_constants or {}
        turn_window = (found.get("turn_words"), found.get("turn_ceiling"))
        control_window = (found.get("control_words"), found.get("control_ceiling"))
        for record in self.records:
            instance = record.instance
            if not isinstance(instance, Instance) or instance.suite != "turns":
                continue
            control = is_control(instance)
            window = control_window if control else turn_window
            stray = not (control or is_conversation(instance))
            if stray or (not control and instance.turns != found.get("turns")):
                kind = f"a conversation of {found.get('turns')} turns"
                raise ValueError(f"{_name(instance)}: neither a control nor {kind}")
            if instance.words != window[0]:
                raise ValueError(f"{_name(instance)}: a floor of {instance.words}, not {window[0]}")
            verdicts = [record.length, *(t.length for t in record.later_turns or [])]
            if any(v is not None and (v.floor, v.ceiling) != window for v in verdicts):
                raise ValueError(f"{_name(instance)}: a length verdict outside its window {window}")
        return self

    @model_validator(mode="after")
    def _positions_records_match_constants(self) -> "RunResult":
        """A positions record is a kind the run's constants list, its target one of their
        lengths and its unit theirs, graded with no length verdict (spec D11 §6)."""
        if self.manifest.suite != "positions":
            return self  # `_records_match_suite` refuses a positions record here
        found = self.manifest.positions_constants or {}
        kinds, lengths = found.get("kinds", []), found.get("lengths", [])
        for record in self.records:
            instance = record.instance
            if not isinstance(instance, Instance) or instance.suite != "positions":
                continue
            length = len(str(instance.params["target"]))
            if instance.procedure_id not in kinds or length not in lengths:
                raise ValueError(
                    f"{_name(instance)}: a target of {length} letters, not a kind of {kinds} at "
                    f"one of {lengths}"
                )
            if instance.params["unit"] != found.get("unit"):
                raise ValueError(f"{_name(instance)}: unit {instance.params['unit']!r}")
            if any(v is not None for v in [record.length, *(a.length for a in record.repairs)]):
                raise ValueError(f"{_name(instance)}: a length verdict, but no floor")
        return self

    @model_validator(mode="after")
    def _records_match_suite(self) -> "RunResult":
        """Every record is of the manifest's suite (spec D9, D10): transforms in a transform run,
        lipograms in a lipogram run, and neither in a constraints run (`suite` unset). A
        lipogram record is of the run's ladder (D11 §1): a length rung the constants list,
        whose length verdicts hold it to its window, in a length run, and none elsewhere."""
        suite = self.manifest.suite
        ladder = self.manifest.lipogram_ladder
        lengths = (self.manifest.lipogram_constants or {}).get("lengths", [])
        for record in self.records:
            found = _suite(record.instance)
            if found != suite:
                raise ValueError(
                    f"{_name(record.instance)}: a {found or 'constraints'} record in a "
                    f"{suite or 'constraints'} suite run"
                )
            if not isinstance(record.instance, Instance) or found != "lipograms":
                continue
            instance = record.instance
            if ladder_of(instance) != ladder or (
                ladder == "length" and instance.words not in lengths
            ):
                raise ValueError(
                    f"{_name(instance)}: a {ladder_of(instance)} ladder record of rung "
                    f"{instance.words} in a {ladder} ladder run (lengths {lengths})"
                )
            verdicts = [record.length, *(a.length for a in record.repairs)]
            window = (floor_of(instance), ceiling_of(instance))
            if any(v is not None and (v.floor, v.ceiling) != window for v in verdicts):
                raise ValueError(f"{_name(instance)}: a length verdict outside its window {window}")
        return self

    @model_validator(mode="after")
    def _records_match_samples(self) -> "RunResult":
        """A record names its sample exactly when the run asked each instance `samples` K > 1
        times, and then one of 0..K-1 (R180)."""
        k = self.manifest.samples
        for record in self.records:
            if (record.sample is None) != (k is None) or (
                k is not None and record.sample is not None and record.sample >= k
            ):
                raise ValueError(
                    f"{_name(record.instance)}: sample {record.sample} in a run of "
                    f"samples = {k or 1}"
                )
        by_sample: dict[int | None, list[Instance | Composite]] = {}
        for record in self.records:
            by_sample.setdefault(record.sample, []).append(record.instance)
        first = by_sample.get(0, [])
        for sample, tasks in sorted((s, t) for s, t in by_sample.items() if s):
            if tasks != first:
                raise ValueError(
                    f"sample {sample} lists other instances than sample 0 ({len(tasks)} records "
                    f"against {len(first)}, or in another order): every sample asks the plan"
                )
        return self

    @model_validator(mode="after")
    def _records_keep_whole_groups(self) -> "RunResult":
        """In a paired plan (`limits`), the records are whole groups: each seed's pair, or its
        every rung, all there or none (rulings R124, R133, R134), whatever the limit says. A
        positions group is one record per kind the run planned, the kinds its records show (a
        language may exclude one; final re-review I3), and its limit a multiple of them. With
        `samples` K > 1 each sample's records are whole groups (R180)."""
        suite, ladder = self.manifest.suite, self.manifest.lipogram_ladder
        tasks = [r.instance for r in self.records]
        kinds = None
        if suite == "positions":
            kinds = len({_name(task) for task in tasks})
            if why := limit_refusal(suite, ladder, self.manifest.limit, kinds):
                raise ValueError(why)
        by_sample: dict[int | None, list[Instance | Composite]] = {}
        for record in self.records:
            by_sample.setdefault(record.sample, []).append(record.instance)
        for sampled in by_sample.values():
            if split := split_groups(sampled, suite, ladder, kinds):
                size = group_size(suite, ladder, kinds)
                raise ValueError(
                    f"a {suite} run's records split a group of {size}: {split[:3]} "
                    "(a limit keeps every group whole)"
                )
        return self

    def write(self, path: Path) -> None:
        text = self.model_dump_json(indent=2)
        if _HAS_PRE_ADDED_REPORT.search(text):
            # pydantic_core, not `json`, so floats keep the form `model_dump_json` gives them
            # (`json.dumps` writes 0.00001 as 1e-05).
            tree = _without_later_keys(json.loads(text))
            text = to_json(tree, indent=2).decode("utf-8")
        path.write_text(text + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> "RunResult":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
