"""Render the prompts for a benchmark instance (spec D5, D6).

A prompt is upstream's parameter-rendered hint plus a fixed wrapper. Nothing in the prompt path
is model-generated. The wrapper asks for exactly one fenced block because extraction takes the
text from exactly one (ruling R13).

A repair prompt (spec D5, ruling R31) is rendered from a `Report` alone: a lead line, the score,
one line per violation, then the same fence instruction the first prompt ended with.
"""

import json

from denckring import Report, Violation, prompt_hint
from denckring.core.protocol import Lang

from denckring_bench.mint import Instance

#: Bump whenever the wrapper text changes; recorded in the run manifest (spec D7).
PROMPT_TEMPLATE_VERSION: str = "1"

#: Bump whenever the repair feedback text or layout changes; recorded in the run manifest.
FEEDBACK_TEMPLATE_VERSION: str = "1"

#: At most this many violations are listed in one feedback message; the rest are counted.
MAX_FEEDBACK_VIOLATIONS: int = 20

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
        "offset": "at offset {offset}",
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
    """The hint rendered with the instance's parameters, then the fence instruction."""
    instruction = _fence_instruction(instance.lang)
    hint = prompt_hint(instance.procedure_id, lang=instance.lang, **instance.params)
    return f"{hint}\n\n{instruction}"


def _quote(value: str) -> str:
    """One line whatever the value holds: newlines and quotes escaped, non-ASCII kept."""
    return json.dumps(value, ensure_ascii=False)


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
    lines = [text["lead"], text["score"].format(score=report.score)]
    shown = report.violations[:MAX_FEEDBACK_VIOLATIONS]
    lines += [_violation_line(v, text) for v in shown]
    if hidden := len(report.violations) - len(shown):
        lines.append(text["more"].format(count=hidden))
    return "\n".join(lines) + f"\n\n{instruction}"


def is_feedback(prompt: str) -> bool:
    """Whether `prompt` is a repair prompt `render_feedback` produced."""
    return any(prompt.startswith(text["lead"] + "\n") for text in _FEEDBACK.values())
