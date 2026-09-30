"""Render the prompts for a benchmark instance (spec D5, D6).

A prompt is the row's bench-owned template rendered with the instance's parameters
(`templates.render_hint`) plus a fixed wrapper. Nothing in the prompt path is model-generated.
The wrapper asks for exactly one fenced block because extraction takes the text from exactly
one (ruling R13).

A repair prompt (spec D5, ruling R31) is rendered from a `Report` alone: a lead line, the score,
one line per violation, then the same fence instruction the first prompt ended with.
"""

import json

from denckring import Report, Violation
from denckring.core.protocol import Lang

from denckring_bench.mint import Instance
from denckring_bench.templates import render_hint

#: Bump whenever the wrapper text or the template file (`data/prompts.<lang>.toml`) changes;
#: recorded in the run manifest (spec D7). A test pins it to the template file's hash.
PROMPT_TEMPLATE_VERSION: str = "1"

#: Bump whenever the repair feedback text or layout changes; recorded in the run manifest.
FEEDBACK_TEMPLATE_VERSION: str = "2"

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

_FEEDBACK: dict[Lang, dict[str, str]] = {
    "en": {
        "lead": "A checker found that your text does not meet the constraint. Revise it.",
        "score": "Score: {score:.3f} (1.000 means the constraint is met).",
        "rule": "rule {rule}",
        "found": "found {found}",
        "expected": "expected {expected}",
        "offset": "at character {offset} of your text, counting from 0",
        "more": "... and {count} more",
    },
}

#: The languages `render_prompt` can wrap, derived from the wrapper text so the two cannot drift.
PROMPT_LANGS: tuple[Lang, ...] = tuple(_FENCE_INSTRUCTION)

#: The languages `render_feedback` can render.
FEEDBACK_LANGS: tuple[Lang, ...] = tuple(lang for lang in _FEEDBACK if lang in _FENCE_INSTRUCTION)


def _fence_instruction(lang: Lang) -> str:
    instruction = _FENCE_INSTRUCTION.get(lang)
    if instruction is None:
        raise ValueError(f"no prompt wrapper for language {lang!r}")
    return instruction


def render_prompt(instance: Instance) -> str:
    """The row's template rendered with the instance's parameters, then the fence instruction."""
    instruction = _fence_instruction(instance.lang)
    hint = render_hint(instance.procedure_id, instance.lang, instance.params)
    return f"{hint}\n\n{instruction}"


def _quote(value: str) -> str:
    """One line whatever the value holds: newlines and quotes escaped, non-ASCII kept, and at
    most `MAX_FEEDBACK_VALUE_CHARS` characters of it."""
    if len(value) > MAX_FEEDBACK_VALUE_CHARS:
        value = value[:MAX_FEEDBACK_VALUE_CHARS] + "…"
    return json.dumps(value, ensure_ascii=False)


def _score(report: Report) -> float:
    """The score to print. An unsatisfied score that would round to 1.000 prints as 0.999, so
    the feedback never tells the model its failed text is perfect."""
    if not report.satisfied and f"{report.score:.3f}" == "1.000":
        return 0.999
    return report.score


def _violation_line(violation: Violation, text: dict[str, str]) -> str:
    parts = [text["rule"].format(rule=violation.rule)]
    if violation.found:
        parts.append(text["found"].format(found=_quote(violation.found)))
    if violation.expected:
        parts.append(text["expected"].format(expected=_quote(violation.expected)))
    if violation.offset is not None:
        parts.append(text["offset"].format(offset=violation.offset))
    return "- " + ", ".join(parts)


def render_feedback(report: Report, lang: Lang) -> str:
    """The repair prompt for an unsatisfied `report`, from the report alone (ruling R31)."""
    text = _FEEDBACK.get(lang)
    if text is None:
        raise ValueError(f"no feedback template for language {lang!r}")
    instruction = _fence_instruction(lang)
    lines = [text["lead"], text["score"].format(score=_score(report))]
    shown = report.violations[:MAX_FEEDBACK_VIOLATIONS]
    lines += [_violation_line(v, text) for v in shown]
    if hidden := len(report.violations) - len(shown):
        lines.append(text["more"].format(count=hidden))
    return "\n".join(lines) + f"\n\n{instruction}"


def is_feedback(prompt: str) -> bool:
    """Whether `prompt` is a repair prompt `render_feedback` produced."""
    return any(prompt.startswith(text["lead"] + "\n") for text in _FEEDBACK.values())
