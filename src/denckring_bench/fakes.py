"""Offline fake models: stand-ins that answer from known texts, for free end-to-end runs.

`golden_fake` answers with each instance's golden text (the easy fake). `witness_fake` answers
with each instance's satisfiability witness (`witnesses`), for medium and hard runs, where a
golden text cannot meet a floor; it cuts every `MISS_EVERY`-th floored answer to half its floor,
so one fake run exercises both a met and a missed floor.

The golden fake:
It exists so the whole pipeline (render, complete, extract, check, aggregate) can be run end to
end for free, and so a fixture run has a known outcome: every golden text passes its own checker.
It never improves on feedback: a repair prompt gets `PLACEHOLDER`, so a minted fake run with
repair rounds exercises the whole repair chain and its repair@k stays flat.

Composites (spec D8): `witness_fake` answers a composite with the witness its draw was proven
by (`composition.composite_witness`), never cut, so a composite fake run passes everything at
every level. `breaking_fake` answers each composite with a text that meets every component but
one and the floor (`broken_witness`), so its joint pass rate is 0 and its component pass rate
(k - 1) / k.

Transforms (spec D9): `apply_fake` answers each transform instance with `denckring.apply`'s
output on its source (`transforms.answer`, proven when it was minted), so a transform fake run
passes everything at every level.

Lipograms (spec D10): `witness_fake` answers each lipogram instance with the witness it was
proven by (`lipograms.witness`, at the suite's floor, never cut), so a lipogram fake run passes
everything. `stray_letter_fake` answers with that witness and one forbidden letter added, so
every answer fails with exactly one `forbidden_letter` violation and still meets the floor.

Chronograms (spec D11 §2): `witness_fake` answers each chronogram instance with the witness it
was proven by (`chronograms.witness`, at its rung's floor, never cut), so a chronogram fake run
passes everything. `overshoot_fake` answers with that witness and one "i" put before its first
word, so every answer meets the floor and fails with a total one above its year.

Vigilance (spec D11 §3): `witness_fake` answers each vigilance instance with the witness it was
proven by (`vigilance.witness`, at its row's floor, never cut), so a vigilance fake run passes
everything. `stray_letter_fake` answers with `vigilance.stray`, that witness with one letter put
before its first word that its row's checker fails, so every answer fails and meets its floor.

Feedback modes (spec D11 §4): `locating_fake` answers first prompts as `stray_letter_fake` does
and repairs only when told where: a repair prompt that gives character offsets gets the previous
answer with the character at each offset removed, any other the previous answer unchanged. So
its stray-letter answers are repaired in one round under `located` feedback and never under
`count` or `blind`.
"""

import re
from collections import deque
from collections.abc import Sequence

from denckring import check

from denckring_bench.chronograms import witness as chronogram_witness
from denckring_bench.composition import (
    Composite,
    Task,
    admissible,
    composite_witness,
    construct,
    role,
    shared_vocabulary,
)
from denckring_bench.extract import extract
from denckring_bench.levels import count_words
from denckring_bench.lipograms import witness as lipogram_witness
from denckring_bench.mint import Instance
from denckring_bench.models import FAKE_BACKEND, Completion, FakeModel, SamplingParams, Turn
from denckring_bench.prompts import is_feedback, render_prompt
from denckring_bench.tiers import met_cases
from denckring_bench.transforms import answer
from denckring_bench.vigilance import stray
from denckring_bench.vigilance import witness as vigilance_witness
from denckring_bench.witnesses import DEFAULT_WORDS, NoWitness, witness

#: What a minted instance (no golden text) gets: well formed, but expected to fail its checker.
PLACEHOLDER = "```\nA plain little text.\n```"

#: Every third answer (the 3rd, 6th, ...) is wrapped in commentary, so a run exercises
#: extraction of a fence with prose around it.
COMMENTARY_EVERY = 3

#: In a witness fake, every fourth instance with a floor (the 1st, 5th, ...) is cut short.
MISS_EVERY = 4


def _golden_text(instance: Instance) -> str | None:
    for case in met_cases(instance.lang):
        if (
            case.procedure == instance.procedure_id
            and case.satisfied
            and dict(case.params) == instance.params
        ):
            return case.text
    return None


def _mapped_fake(responses: dict[str, str], model_id: str) -> FakeModel:
    """A `FakeModel` answering each prompt in `responses` with its answer and every repair
    prompt with `PLACEHOLDER`; any other prompt raises `KeyError`."""

    def respond(prompt: str) -> str:
        if prompt not in responses and is_feedback(prompt):
            return PLACEHOLDER
        return responses[prompt]

    return FakeModel(respond, id=model_id)


def golden_fake(instances: Sequence[Task]) -> FakeModel:
    """A `FakeModel` that answers each instance's prompt with its golden text in a fence.

    Instances without a golden text (minted ones, composites) get `PLACEHOLDER`, and so does
    every repair
    prompt. Any other prompt that is not one of `instances` raises `KeyError`, as any
    `FakeModel` mapping miss does.
    """
    responses: dict[str, str] = {}
    for index, instance in enumerate(instances, start=1):
        text = None
        if isinstance(instance, Instance) and instance.origin == "fixture":
            text = _golden_text(instance)
        answer = PLACEHOLDER if text is None else f"```\n{text}\n```"
        if index % COMMENTARY_EVERY == 0:
            answer = f"Here is my attempt:\n\n{answer}\n\nI hope that fits the brief."
        responses[render_prompt(instance)] = answer

    return _mapped_fake(responses, "golden-fake")


def _fenced(text: str, index: int) -> str:
    answer = f"```\n{text}\n```"
    if index % COMMENTARY_EVERY == 0:
        answer = f"Here is my attempt:\n\n{answer}\n\nI hope that fits the brief."
    return answer


def witness_fake(instances: Sequence[Task]) -> FakeModel:
    """A `FakeModel` that answers each instance's prompt with its witness in a fence.

    The 1st, 5th, 9th, ... single-row instance with a word floor gets its witness cut to half
    the floor (whitespace-separated pieces), so it misses the floor. A composite gets its full
    composite witness, and a lipogram the witness it was proven by. An instance without a
    witness, and
    every repair prompt, gets `PLACEHOLDER`; any other prompt raises `KeyError`.

    Instances that render the same prompt (a parameterless row at n > 1) get their answers in
    plan order, one per call, so a run in plan order gives each its own; a call past the last
    repeats the last.
    """
    responses: dict[str, deque[str]] = {}
    floored = 0
    for index, instance in enumerate(instances, start=1):
        if isinstance(instance, Composite):
            text: str | None = composite_witness(instance.components, instance.lang)
        elif instance.suite == "lipograms":
            text = lipogram_witness(instance)
        elif instance.suite == "chronogram":
            text = chronogram_witness(instance)
        elif instance.suite == "vigilance":
            text = vigilance_witness(instance)
        else:
            text = witness(instance)
        if text is not None and isinstance(instance, Instance) and instance.word_floor is not None:
            if floored % MISS_EVERY == 0:
                text = " ".join(text.split()[: instance.word_floor // 2])
            floored += 1
        answer = PLACEHOLDER if text is None else _fenced(text, index)
        responses.setdefault(render_prompt(instance), deque()).append(answer)

    def respond(prompt: str) -> str:
        if prompt not in responses and is_feedback(prompt):
            return PLACEHOLDER
        queue = responses[prompt]
        return queue.popleft() if len(queue) > 1 else queue[0]

    return FakeModel(respond, id="witness-fake")


def broken_witness(composite: Composite, only: int | None = None) -> tuple[int, str]:
    """A text meeting every component of `composite` but one, and its floor, with the index of
    the component it breaks; `NoWitness` if none is found.

    The broken component is a lexical one: the first that works in component order, or with
    `only` the component at that index. The text
    is the other components' construction (`composition.construct`) from the words they all
    admit, first from only those the broken component rejects, then from all of them with
    those first; each candidate is checked, so the claim holds whatever the construction does.
    """
    lang, parts = composite.lang, composite.components
    count = composite.word_floor or DEFAULT_WORDS
    for index, target in enumerate(parts):
        if role(target.procedure_id) != "lexical" or only not in (None, index):
            continue
        others = [c for i, c in enumerate(parts) if i != index]
        vocab = shared_vocabulary(others)
        kept = admissible(target)
        rejected = [w for w in vocab if w not in kept]
        for words in (rejected, rejected + [w for w in vocab if w in kept]):
            try:
                text = construct(others, words, count)
            except NoWitness:
                continue
            verdicts = [check(c.procedure_id, text, lang=lang, **c.params).satisfied for c in parts]
            floor_met = composite.word_floor is None or count_words(text, lang) >= count
            if floor_met and verdicts == [i != index for i in range(len(parts))]:
                return index, text
    raise NoWitness(f"{composite.name}: no text breaks exactly one component")


def breaking_fake(instances: Sequence[Task]) -> FakeModel:
    """A `FakeModel` that answers each composite's prompt with `broken_witness` in a fence: every
    component met but one, the floor met. A single-row instance and every repair prompt get
    `PLACEHOLDER`; any other prompt raises `KeyError`."""
    responses: dict[str, str] = {}
    for index, instance in enumerate(instances, start=1):
        answer = PLACEHOLDER
        if isinstance(instance, Composite):
            answer = _fenced(broken_witness(instance)[1], index)
        responses[render_prompt(instance)] = answer

    return _mapped_fake(responses, "breaking-fake")


def apply_fake(instances: Sequence[Task]) -> FakeModel:
    """A `FakeModel` that answers each transform instance's prompt with `transforms.answer`, its
    `denckring.apply` output, in a fence (every third with commentary around it). Any other
    instance, and every repair prompt, gets `PLACEHOLDER`; any other prompt raises `KeyError`.
    """
    responses: dict[str, str] = {}
    for index, instance in enumerate(instances, start=1):
        answer_text = PLACEHOLDER
        if isinstance(instance, Instance) and instance.suite == "transforms":
            answer_text = _fenced(answer(instance), index)
        responses[render_prompt(instance)] = answer_text

    return _mapped_fake(responses, "apply-fake")


def stray_letter(instance: Instance) -> str:
    """A lipogram instance's witness with its first forbidden letter put before the first word:
    one forbidden letter, in a word, the word count unchanged."""
    first, rest = lipogram_witness(instance).split(" ", 1)
    return f"{instance.params['forbidden'][0]}{first} {rest}"


def stray_letter_fake(instances: Sequence[Task]) -> FakeModel:
    """A `FakeModel` that answers each lipogram instance's prompt with `stray_letter`, and each
    vigilance instance's with `vigilance.stray`, in a fence (every third with commentary around
    it): the floor met, one letter its checker fails. Any other instance, and every repair
    prompt, gets `PLACEHOLDER`; any other prompt raises `KeyError`. Instances that render the
    same prompt (`prisoners_constraint` at n > 1) share the last one's answer.
    """
    responses: dict[str, str] = {}
    for index, instance in enumerate(instances, start=1):
        answer_text = PLACEHOLDER
        if isinstance(instance, Instance) and instance.suite == "lipograms":
            answer_text = _fenced(stray_letter(instance), index)
        elif isinstance(instance, Instance) and instance.suite == "vigilance":
            answer_text = _fenced(stray(instance), index)
        responses[render_prompt(instance)] = answer_text

    return _mapped_fake(responses, "stray-letter-fake")


def overshoot(instance: Instance) -> str:
    """A chronogram instance's witness with an "i" put before its first word: the floor met, the
    total one above the year."""
    return f"i{chronogram_witness(instance)}"


def overshoot_fake(instances: Sequence[Task]) -> FakeModel:
    """A `FakeModel` that answers each chronogram instance's prompt with `overshoot` in a fence
    (every third with commentary around it): every answer fails by +1. Any other instance, and
    every repair prompt, gets `PLACEHOLDER`; any other prompt raises `KeyError`."""
    responses: dict[str, str] = {}
    for index, instance in enumerate(instances, start=1):
        answer_text = PLACEHOLDER
        if isinstance(instance, Instance) and instance.suite == "chronogram":
            answer_text = _fenced(overshoot(instance), index)
        responses[render_prompt(instance)] = answer_text

    return _mapped_fake(responses, "overshoot-fake")


#: Where a located feedback line places a violation (`prompts._FEEDBACK`'s `offset`).
_OFFSET = re.compile(r"at character (\d+) of your text, counting from 0")


class LocatingFake:
    """A model that repairs only when told where (spec D11 §4): first prompts are answered by
    `first`; a repair prompt gets the previous answer's extracted text with the character at
    every offset the prompt names removed, in a fence, so a prompt naming none gets the previous
    text back unchanged."""

    backend = FAKE_BACKEND

    def __init__(self, first: FakeModel, id: str = "locating-fake") -> None:
        self.id = id
        self._first = first

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
        return self._first.complete(prompt, params=params)

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        if not history or not is_feedback(prompt):
            return self._first.converse(history, prompt, params=params)
        previous = history[-1].completion
        text = extract(previous.text, stop_reason=previous.stop_reason).text or ""
        for offset in sorted({int(m) for m in _OFFSET.findall(prompt)}, reverse=True):
            text = text[:offset] + text[offset + 1 :]
        answer = FakeModel(lambda _: f"```\n{text}\n```", id=self.id)
        return answer.converse(history, prompt, params=params)


def locating_fake(instances: Sequence[Task]) -> LocatingFake:
    """`stray_letter_fake`'s first answers, repaired only by located feedback (`LocatingFake`)."""
    return LocatingFake(stray_letter_fake(instances))
