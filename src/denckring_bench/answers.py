"""Scoring answers made outside the bench (spec D19, ruling R204).

An outside harness answers the frozen set's prompts (`frozen`) and writes an answers file: JSONL,
each line `{"unit_key": ..., "answer": ...}`, the model's raw reply to that unit's prompt.
`score` re-mints each seed's plan, refuses unless it is the frozen file's, and runs the ordinary
`run.run` path with an `AnswersModel`, which replies from the file in the frozen order and checks
each prompt `run` sends against its unit's frozen prompt. The result is an ordinary
result file per seed, whose backend is `answers` and whose manifest records the answers file's
SHA-256 and the frozen version (`models.AnswersSource`). Such a result is always off-protocol
(`protocol.departures`): the bench did not make the calls.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from denckring_bench import frozen
from denckring_bench.frozen import FrozenItem
from denckring_bench.manifest import RunResult
from denckring_bench.models import (
    AnswersSource,
    Backend,
    Completion,
    ModelCallError,
    ModelSetupError,
    SamplingParams,
    Turn,
)
from denckring_bench.pooling import instance_key
from denckring_bench.protocol import load as load_protocol
from denckring_bench.run import run, select_rows

__all__ = [
    "AnswerLine",
    "AnswersModel",
    "AnswersRefused",
    "load_answers",
    "out_name",
    "score",
    "score_files",
]


class AnswersRefused(ValueError):
    """An answers or frozen file `score` will not grade; the CLI exits 2 and writes nothing."""


class AnswerLine(BaseModel):
    """One line of an answers file."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    unit_key: str
    answer: str


def load_answers(data: bytes, known: set[str]) -> dict[str, str]:
    """The answers in `data` (an answers file's bytes) by unit key. Refused: a line that is not
    one `AnswerLine` (blank lines are skipped), a key given twice, and a key not in `known`."""
    found: dict[str, str] = {}
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise AnswersRefused(f"the answers file is not UTF-8: {error}") from error
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            parsed = AnswerLine.model_validate(json.loads(line))
        except (ValueError, ValidationError) as error:
            raise AnswersRefused(
                f'answers line {number} is not {{"unit_key": str, "answer": str}}: {error}'
            ) from error
        if parsed.unit_key in found:
            raise AnswersRefused(f"answers line {number}: unit_key {parsed.unit_key} is repeated")
        if parsed.unit_key not in known:
            raise AnswersRefused(
                f"answers line {number}: unit_key {parsed.unit_key} is not in the frozen file"
            )
        found[parsed.unit_key] = parsed.answer
    return found


class AnswersModel:
    """A `Model` that replies to the frozen units in file order with each one's answer.

    The prompt alone does not name a unit: two instances that differ only in their mint seed
    render one prompt and have two keys. So the model answers by position: `run` asks the
    seeds' plans in the frozen file's order (`score` checks that it is the plan), and each call
    must carry its unit's frozen prompt. A call off its prompt, past the last unit, or a repair
    turn (score is single-turn) raises `ModelSetupError`, which stops the run. A unit without an
    answer raises `ModelCallError`, which `run` records as that instance's error. It reports no
    thinking and no usage.
    """

    def __init__(
        self,
        model_id: str,
        answers: Mapping[str, str],
        items: Sequence[FrozenItem],
        source: AnswersSource,
    ) -> None:
        self.id = model_id
        self.backend = Backend(name="answers", answers=source)
        self._answers = dict(answers)
        self._items = list(items)
        self._next = 0

    @property
    def asked(self) -> int:
        """How many units have been asked for."""
        return self._next

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
        if self._next >= len(self._items):
            raise ModelSetupError("run asked for more units than the frozen file holds")
        item = self._items[self._next]
        self._next += 1
        if prompt != item.prompt:
            raise ModelSetupError(
                f"run sent unit {item.unit_key} (seed {item.seed}, index {item.index}) a prompt "
                "other than its frozen one"
            )
        answer = self._answers.get(item.unit_key)
        if answer is None:
            raise ModelCallError(f"no answer for unit {item.unit_key}")
        return Completion(
            text=answer,
            stop_reason=None,
            refusal_category=None,
            input_tokens=0,
            output_tokens=0,
            latency_s=0.0,
            model=self.id,
        )

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        if history:
            raise ModelSetupError("score is single-turn: an answers file answers no repair turn")
        return Turn(prompt=prompt, completion=self.complete(prompt, params=params))


def _label(items: Sequence[FrozenItem]) -> str:
    labels = sorted({item.label for item in items})
    if len(labels) != 1:
        raise AnswersRefused(f"a frozen file holds one label, not {labels or 'none'}")
    if labels[0] not in frozen.FROZEN_SUITES:
        raise AnswersRefused(f"{labels[0]!r} is not a frozen label")
    return labels[0]


def score(
    frozen_items: Sequence[FrozenItem],
    answers_data: bytes,
    model_id: str,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[int, RunResult]:
    """Grade `answers_data` (an answers file's bytes) against `frozen_items` (one label's frozen
    file): per seed, in file order, re-mint the label's plan with the frozen arguments
    (`frozen.build`), refuse unless its keys and prompts are the file's in order, and run it
    with an `AnswersModel`. Returns each seed's result. Every refusal of the files comes before
    any run; a run that strays from the frozen prompts stops (`ModelSetupError`)."""
    label = _label(frozen_items)
    args = frozen.FROZEN_SUITES[label]
    answers = load_answers(answers_data, {item.unit_key for item in frozen_items})
    seeds = list(dict.fromkeys(item.seed for item in frozen_items))
    for seed in seeds:
        ours = [(i.unit_key, i.prompt) for i in frozen.build(label, seed)]
        theirs = [(i.unit_key, i.prompt) for i in frozen_items if i.seed == seed]
        if ours != theirs:
            raise AnswersRefused(
                f"{label} seed {seed}: the frozen file's units are not the plan this bench "
                f"mints (frozen version {frozen.FROZEN_VERSION})"
            )
    if [i.seed for i in frozen_items] != sorted((i.seed for i in frozen_items), key=seeds.index):
        raise AnswersRefused(f"{label}: the frozen file's seeds are interleaved, not in turn")
    source = AnswersSource(
        sha256=hashlib.sha256(answers_data).hexdigest(), frozen_version=frozen.FROZEN_VERSION
    )
    model = AnswersModel(model_id, answers, frozen_items, source)
    # The bench set no budget; the protocol's is recorded so the departure named is the cause.
    params = SamplingParams(max_tokens=load_protocol().max_tokens)
    rows, excluded = select_rows(args.suite, args.lang, args.ladder, args.level)
    results: dict[int, RunResult] = {}
    for seed in seeds:
        result = run(
            rows,
            model,
            params,
            lang=args.lang,
            seed=seed,
            n=args.n,
            origin="minted",
            limit=None,
            excluded=excluded,
            level=args.level,
            suite=args.suite,
            ladder=args.ladder,
            clock=clock,
        )
        ran = [instance_key(record.instance) for record in result.records]
        if ran != [i.unit_key for i in frozen_items if i.seed == seed]:
            raise AnswersRefused(f"{label} seed {seed}: the run's units are not the frozen file's")
        results[seed] = result
    if model.asked != len(frozen_items):
        raise AnswersRefused(f"{label}: run asked {model.asked} of {len(frozen_items)} units")
    return results


def out_name(label: str, seed: int) -> str:
    """A scored seed's result file name in `score`'s output directory."""
    return f"{label}-seed{seed}.json"


def score_files(frozen_path: Path, answers_path: Path, model_id: str, out_dir: Path) -> list[Path]:
    """`score` the files and write each seed's result into the new directory `out_dir` (refused
    if it exists, and created only once every seed has run). Returns the written paths."""
    if out_dir.exists():
        raise AnswersRefused(f"{out_dir} exists; move it aside or choose another --out-dir")
    try:
        items = frozen.load(frozen_path)
    except (ValidationError, UnicodeDecodeError) as error:
        raise AnswersRefused(f"{frozen_path} is not a frozen file: {error}") from error
    results = score(items, answers_path.read_bytes(), model_id)
    label = _label(items)
    out_dir.mkdir(parents=True)
    paths = []
    for seed, result in results.items():
        path = out_dir / out_name(label, seed)
        result.write(path)
        paths.append(path)
    return paths
