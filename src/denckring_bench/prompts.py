"""Render the prompts for a benchmark instance (spec D5, D6).

A prompt is the row's bench-owned template rendered with the instance's parameters
(`templates.render_hint`) plus a fixed wrapper. Nothing in the prompt path is model-generated.
The wrapper asks for exactly one fenced block because extraction takes the text from exactly
one (ruling R13). An instance with a word floor (`levels`: an open row at medium or hard) gets
one more wrapper line between the two, "Write at least N words (numerals do not count).";
the templates never state a length, so they stay the catalogue text. An instance without a
floor (every easy one) renders exactly as before levels existed.

A repair prompt (spec D5, ruling R31) is rendered from a `Report` and the bench's length verdict
alone: a lead line (a floor missed by a text the checker passed says so, not that the checker
failed it), the score (the bench's: the checker's times `min(1, words/floor)`), a
`below_word_floor` line if the floor was missed, one line per checker violation, then the same
fence instruction the first prompt ended with. An answer
with no text to check (`empty`, `ambiguous`; ruling R41) gets a fixed format message instead: what
was wrong, then the same fence instruction.
"""

import json

from denckring import Report, Violation
from denckring.core.protocol import Lang

from denckring_bench.extract import ExtractionStatus
from denckring_bench.levels import BELOW_WORD_FLOOR, LengthVerdict
from denckring_bench.mint import Instance
from denckring_bench.templates import render_hint

#: Bump whenever the wrapper text or the template file (`data/prompts.<lang>.toml`) changes;
#: recorded in the run manifest (spec D7). A test pins it to the template file's hash.
PROMPT_TEMPLATE_VERSION: str = "4"

#: Bump whenever the repair feedback text or layout changes; recorded in the run manifest.
FEEDBACK_TEMPLATE_VERSION: str = "5"

#: At most this many violations are listed in one feedback message; the rest are counted.
MAX_FEEDBACK_VIOLATIONS: int = 20

#: A `found` or `expected` value longer than this is cut to it and ends in an ellipsis, so one
#: checker that reports whole paragraphs cannot make every repair round expensive.
MAX_FEEDBACK_VALUE_CHARS: int = 200

_FENCE_INSTRUCTION: dict[Lang, str] = {
    "en": (
        "Write only the text itself. Put it inside a single fenced code block (```), "
        "with nothing else inside the block."
    ),
}

#: The wrapper line stating an instance's word floor (`levels`).
#: Numerals are named because they are the one plausible thing `levels.count_words` skips.
_WORD_FLOOR: dict[Lang, str] = {"en": "Write at least {floor} words (numerals do not count)."}

_FEEDBACK: dict[Lang, dict[str, str]] = {
    "en": {
        "lead": "A checker found that your text does not meet the constraint. Revise it.",
        "floor_lead": "Your text meets the constraint but is too short. Revise it.",
        "score": "Score: {score:.3f} (1.000 means the constraint is met).",
        "rule": "rule {rule}",
        "found": "found {found}",
        "expected": "expected {expected}",
        "offset": "at character {offset} of your text, counting from 0",
        "more": "... and {count} more",
        "floor_found": "{words} words",
        "floor_expected": "at least {floor} words",
    },
}

#: The format messages (ruling R41), by the extraction status they answer. Each starts with a line
#: no score feedback starts with, so `is_feedback` tells them apart from a first prompt.
_FORMAT_FEEDBACK: dict[Lang, dict[str, str]] = {
    "en": {
        "empty": (
            "Your answer contained no text to check: it was empty, or its fenced block was. "
            "Write the text again."
        ),
        "ambiguous": (
            "Your answer could not be checked because it did not contain exactly one fenced "
            "code block: it had more than one, or one that was never closed. Write the text "
            "again."
        ),
    },
}

#: The extraction statuses that get a format message; `refused` and errors end the chain.
FORMAT_REPAIR_STATUSES: tuple[ExtractionStatus, ...] = ("empty", "ambiguous")

#: The languages `render_prompt` can wrap at every level, derived from the wrapper text so the
#: two cannot drift.
PROMPT_LANGS: tuple[Lang, ...] = tuple(lang for lang in _FENCE_INSTRUCTION if lang in _WORD_FLOOR)

#: The languages `render_feedback` can render.
FEEDBACK_LANGS: tuple[Lang, ...] = tuple(
    lang for lang in _FEEDBACK if lang in _FORMAT_FEEDBACK and lang in _FENCE_INSTRUCTION
)


def _fence_instruction(lang: Lang) -> str:
    instruction = _FENCE_INSTRUCTION.get(lang)
    if instruction is None:
        raise ValueError(f"no prompt wrapper for language {lang!r}")
    return instruction


def render_prompt(instance: Instance) -> str:
    """The row's template rendered with the instance's parameters, the word floor if the
    instance has one, then the fence instruction."""
    instruction = _fence_instruction(instance.lang)
    hint = render_hint(instance.procedure_id, instance.lang, instance.params)
    if instance.word_floor is None:
        return f"{hint}\n\n{instruction}"
    floor = _WORD_FLOOR.get(instance.lang)
    if floor is None:
        raise ValueError(f"no word-floor wrapper for language {instance.lang!r}")
    return f"{hint}\n\n{floor.format(floor=instance.word_floor)}\n\n{instruction}"


def _quote(value: str) -> str:
    """One line whatever the value holds: newlines and quotes escaped, non-ASCII kept, and at
    most `MAX_FEEDBACK_VALUE_CHARS` characters of it."""
    if len(value) > MAX_FEEDBACK_VALUE_CHARS:
        value = value[:MAX_FEEDBACK_VALUE_CHARS] + "…"
    return json.dumps(value, ensure_ascii=False)


def _score(report: Report, length: LengthVerdict | None) -> float:
    """The bench's score to print: the checker's, times `min(1, words/floor)` with a floor. An
    unsatisfied score that would round to 1.000 prints as 0.999, so the feedback never tells
    the model its failed text is perfect."""
    score = report.score * (1.0 if length is None else length.factor)
    satisfied = report.satisfied and (length is None or length.met)
    if not satisfied and f"{score:.3f}" == "1.000":
        return 0.999
    return score


def _violation_line(violation: Violation, text: dict[str, str]) -> str:
    parts = [text["rule"].format(rule=violation.rule)]
    if violation.found:
        parts.append(text["found"].format(found=_quote(violation.found)))
    if violation.expected:
        parts.append(text["expected"].format(expected=_quote(violation.expected)))
    if violation.offset is not None:
        parts.append(text["offset"].format(offset=violation.offset))
    return "- " + ", ".join(parts)


def render_feedback(report: Report, lang: Lang, length: LengthVerdict | None = None) -> str:
    """The repair prompt for an answer the bench failed, from its `report` and its `length`
    verdict alone (ruling R31). A missed floor comes first, so the violation cap never hides it.
    """
    text = _FEEDBACK.get(lang)
    if text is None:
        raise ValueError(f"no feedback template for language {lang!r}")
    instruction = _fence_instruction(lang)
    lead = text["lead"] if not report.satisfied else text["floor_lead"]
    lines = [lead, text["score"].format(score=_score(report, length))]
    if length is not None and not length.met:
        floor = Violation(
            rule=BELOW_WORD_FLOOR,
            found=text["floor_found"].format(words=length.words),
            expected=text["floor_expected"].format(floor=length.floor),
        )
        lines.append(_violation_line(floor, text))
    shown = report.violations[:MAX_FEEDBACK_VIOLATIONS]
    lines += [_violation_line(v, text) for v in shown]
    if hidden := len(report.violations) - len(shown):
        lines.append(text["more"].format(count=hidden))
    return "\n".join(lines) + f"\n\n{instruction}"


def render_format_feedback(status: ExtractionStatus, lang: Lang) -> str:
    """The repair prompt for an answer whose extraction `status` was `empty` or `ambiguous`."""
    text = _FORMAT_FEEDBACK.get(lang)
    if text is None:
        raise ValueError(f"no feedback template for language {lang!r}")
    if status not in text:
        raise ValueError(f"no format feedback for extraction status {status!r}")
    return f"{text[status]}\n\n{_fence_instruction(lang)}"


def is_feedback(prompt: str) -> bool:
    """Whether `prompt` is a repair prompt `render_feedback` or `render_format_feedback` made."""
    leads = [text[key] for text in _FEEDBACK.values() for key in ("lead", "floor_lead")]
    leads += [line for text in _FORMAT_FEEDBACK.values() for line in text.values()]
    return any(prompt.startswith(lead + "\n") for lead in leads)
