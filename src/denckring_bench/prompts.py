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

A composite (spec D8, ruling R61) gets its own wrapper: a head line saying the text must meet
every numbered constraint at once, each component's rendered template numbered in component
order, the floor line when the composite has a floor, and the fence instruction. Its repair
feedback gives the composite's lead and score, a missed floor, then each constraint by number,
met or with its score and violations (capped per constraint as above). Both are versioned by
`COMPOSITE_TEMPLATE_VERSION`; a composite's format message is the single row's.

A transform instance (spec D9) is its row's transform template (`data/transforms.<lang>.toml`)
rendered with its parameters, then its source text in a fenced block under a label, then the
fence instruction; it never has a floor. Its repair feedback (ruling R73) never shows an
`expected` value or a `found` one, since for a transform those are the answer, piece by piece
(or, for an unturned boustrophedon line, the line turned): it gives the lead, the score and, per
violation, the rule and the checker's character offset into the model's text, with violations
the checker gives no offset collapsed into one line per rule and counted. Its format messages are
the single row's. The transform text, with the drawing constants, is versioned by
`TRANSFORM_TEMPLATE_VERSION`.

A lipogram instance (spec D10) is the suite's template (`data/lipograms.<lang>.toml`) rendered
with its forbidden letters, each quoted, and the suite's floor (`lipograms.LIPOGRAM_WORDS`) as
its `{words}`, then the fence instruction; it has no separate floor line, since the template
states the floor. The template, with the drawing constants, is versioned by
`LIPOGRAM_TEMPLATE_VERSION`.

A chronogram instance (spec D11 §2) is the suite's template (`data/chronograms.<lang>.toml`)
rendered with its year and its rung's floor as `{words}`, then the fence instruction; it has no
separate floor line either. Its repair feedback is the constraints suite's: the checker's
`expected` and `found` are the year and the answer's total (ruling R103). The template, with
the drawing constants, is versioned by `CHRONOGRAM_TEMPLATE_VERSION`.

A vigilance instance (spec D11 §3, ruling R105) is its row's constraints template rendered with
its parameters, then the levels' floor line at its floor (`Instance.words`) if its row has one,
then the fence instruction: a pool row's prompt at medium or hard, at the suite's floor. Its
repair feedback is the constraints suite's. The rows' templates, the floor line and the drawing
constants are versioned by `VIGILANCE_TEMPLATE_VERSION`.

A turns instance (spec D11 §5) is one turn of a conversation or its control, rendered from the
suite's template for its part (`data/turns.<lang>.toml`, `turns.part_of`) with the letters it
names (`turns.stated_letters`: a later turn only the one it adds) and its window as `{words}` and
`{ceiling}`, then the fence instruction. A turn's earlier prompts and answers are the
conversation's history, never repeated in its prompt. The suite has no repair. The templates,
with the drawing constants, are versioned by `TURNS_TEMPLATE_VERSION`.

A positions instance (spec D11 §6) is its kind's template (`data/positions.<lang>.toml`)
rendered with its target, letter by letter, and the target's length as `{words}`, then the
fence instruction; it has no floor, since the checker counts the words. Its repair feedback is
the constraints suite's: a `wrong_letter`'s `expected` is a letter of the target the prompt
already shows (ruling R129). The templates, with the drawing constants, are versioned by
`POSITIONS_TEMPLATE_VERSION`.

Every suite's score feedback has three modes (spec D11 §4, `FeedbackMode`). `located`, the
default, is everything above, unchanged. `count` keeps the suite's lead and score lines (a
composite's per-constraint lines too) and replaces the violation lines with one line per rule
and its number of violations, a missed floor or ceiling as its bench rule counted once: no
offset, no found or expected value, no word count. `blind` is one fixed line, the same for every
suite and every failure, and the fence instruction: no score, no rule, no constraint number. The
format messages are the same in every mode. The `count` and `blind` text is versioned by
`FEEDBACK_MODE_TEMPLATE_VERSION`.

Every version above is English's. German (spec D18, R192, R193) has its own templates
(`data/*.de.toml`) and wrapper text (the `"de"` entries below), and its own versions, the
`"de"` entries of the `*_VERSIONS` tables, each starting at "1"; their `"en"` entries are the
constants above, so English never moves with German. A run's manifest records its language's
entry. The composite, transform, turns and positions text has no German, and their versions stay
English.
"""

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Literal

from denckring import Lang, Report, Violation

from denckring_bench.composition import Composite
from denckring_bench.extract import ExtractionStatus
from denckring_bench.levels import ABOVE_WORD_CEILING, BELOW_WORD_FLOOR, LengthVerdict
from denckring_bench.lipograms import ceiling_words, floor_words, ladder_of
from denckring_bench.mint import Instance
from denckring_bench.positions import LENGTHS, draw_target_words
from denckring_bench.templates import render_hint
from denckring_bench.turns import ceiling_words as turn_ceiling
from denckring_bench.turns import floor_words as turn_floor
from denckring_bench.turns import part_of, stated_letters

#: Bump whenever the wrapper text or the template file (`data/prompts.<lang>.toml`) changes;
#: recorded in the run manifest (spec D7). A test pins it to the template file's hash.
#: "6": supervocalic asks for a string of letters, as one word or several, that need not be a
#: real word (ruling R202).
#: "5": the templates of the 14 rows that refuse a copy of their source say so (denckring 0.4.0),
#: and eodermdrome's states its checker's default two-letter floor (ruling R144).
PROMPT_TEMPLATE_VERSION: str = "6"

#: Bump whenever the repair feedback text or layout changes; recorded in the run manifest.
FEEDBACK_TEMPLATE_VERSION: str = "5"

#: How much a repair prompt tells (spec D11 §4): `located` (D5's feedback, every suite's as it
#: was), `count` (the score and the violations per rule) or `blind` (only that the text fails).
FeedbackMode = Literal["located", "count", "blind"]

#: Every feedback mode, the default first.
FEEDBACK_MODES: tuple[FeedbackMode, ...] = ("located", "count", "blind")

#: Bump whenever the `count` or `blind` feedback text (`_FEEDBACK_MODES`) or the way they are
#: laid out changes (spec D11 §4, ruling R113); recorded in the manifest of a run in either mode.
#: `located` feedback is every suite's own, versioned as it was.
FEEDBACK_MODE_TEMPLATE_VERSION: str = "1"

#: Bump whenever the composite wrapper or the composite repair feedback text changes (ruling
#: R61); recorded in a composite run's manifest. Single-row text is versioned above.
COMPOSITE_TEMPLATE_VERSION: str = "1"

#: "2": N+7 fillers are no nouns, the slenderizing letter is weighted, transform feedback (R73).
#: "3": feedback offsets point into the model's own text, not the stripped one (review M1).
#: "4": the drawing constants cover the word data's content (lipogram final review M10).
#: "5": N+7's template says a copy fails, and its instances carry no `ambiguous_nouns`, since
#: denckring 0.4.0 reads a supplied dictionary strictly by default (ADR 0055); transform answers
#: are graded as extracted, no line stripped (R74 retired: denckring 0.3.2 strips turned lines).
#: Bump whenever the transform wrapper (`_SOURCE_LABEL`), its feedback, the transform template file
#: (`data/transforms.<lang>.toml`) or the transform drawing constants
#: (`transforms.drawing_constants`) change; recorded in a transform run's manifest. A test pins
#: it to all three.
TRANSFORM_TEMPLATE_VERSION: str = "5"

#: Bump whenever the lipogram template file (`data/lipograms.<lang>.toml`), the way it renders
#: the letters (`templates.show_letters`), the lipogram wrapper or the lipogram drawing constants
#: (`lipograms.drawing_constants`) change; a lipogram run's manifest will record it. A test pins
#: it to them.
#: "2": one letter reads `the letter "r"`, more `any of the letters ...` (ruling R77); the
#: constants cover the lexicon's content. "3": the template states the floor's counting rule,
#: "(numerals do not count)", as the levels floor line does (ruling R82).
LIPOGRAM_TEMPLATE_VERSION: str = "3"

#: Bump whenever the length ladder's template file (`data/lipograms-length.<lang>.toml`), the
#: letters' rendering, its window feedback (`_CEILING_FEEDBACK`) or its drawing constants
#: (`lipograms.length_constants`, D10's included) change (spec D11 §1, ruling R93); a
#: length-ladder run's manifest records it. A test pins it to them. The size ladder's prompts
#: are `LIPOGRAM_TEMPLATE_VERSION`'s and never move with it.
LIPOGRAM_LENGTH_TEMPLATE_VERSION: str = "1"

#: Bump whenever the chronogram template file (`data/chronograms.<lang>.toml`), its wrapper or
#: its drawing constants (`chronograms.constants`) change (spec D11 §2); a chronogram run's
#: manifest records it. A test pins it to them.
CHRONOGRAM_TEMPLATE_VERSION: str = "1"

#: Bump whenever a vigilance row's constraints template, the floor line (`_WORD_FLOOR`), the
#: fence instruction or the drawing constants (`vigilance.constants`) change (spec D11 §3,
#: ruling R105); a vigilance run's manifest records it. A test pins it to them.
#: "2": tautogram initials leave at least 100 words, letter-bank witnesses are words (R110).
#: It moves with `PROMPT_TEMPLATE_VERSION` whenever one of the six rows' templates changes.
VIGILANCE_TEMPLATE_VERSION: str = "2"

#: Bump whenever the turns template file (`data/turns.<lang>.toml`), the letters' rendering, the
#: turns wrapper or the drawing constants (`turns.constants`) change (spec D11 §5); a turns run's
#: manifest records it. A test pins it to them.
#: "2": a refused or empty turn goes back as `TURN_PLACEHOLDER` (ruling R125).
TURNS_TEMPLATE_VERSION: str = "2"

#: What a conversation sends back in place of a turn's answer that was a refusal or had no
#: text (spec D11 §5, ruling R125), so the next turn's request is well formed and the
#: conversation continues (R120). Versioned by `TURNS_TEMPLATE_VERSION`.
TURN_PLACEHOLDER: dict[Lang, str] = {"en": "(No text.)"}


#: Bump whenever the positions template file (`data/positions.<lang>.toml`), the target's
#: rendering (`templates.show_spelled`), its wrapper or the drawing constants
#: (`positions.constants`) change (spec D11 §6); a positions run's manifest records it. A test
#: pins it to them.
#: "2": both kinds draw one target from their shared letters (ruling R132); the template says
#: digits and periods split words, so numbers go in words and abbreviations are avoided.
#: "3": the target is real lexicon words of shared letters, named and spelled (R154); not
#: comparable with "2".
POSITIONS_TEMPLATE_VERSION: str = "3"

#: Each version per language (spec D18, R193): `"en"` is the constant above, `"de"` the German
#: text's, pinned by tests/test_german_prompts.py to its German inputs (the German template
#: file, the German wrapper text it covers and the suite's German constants). Bump an entry when
#: that language's inputs change; a German change never moves an English version.
PROMPT_TEMPLATE_VERSIONS: dict[Lang, str] = {"en": PROMPT_TEMPLATE_VERSION, "de": "2"}
FEEDBACK_TEMPLATE_VERSIONS: dict[Lang, str] = {"en": FEEDBACK_TEMPLATE_VERSION, "de": "1"}
FEEDBACK_MODE_TEMPLATE_VERSIONS: dict[Lang, str] = {
    "en": FEEDBACK_MODE_TEMPLATE_VERSION,
    "de": "1",
}
LIPOGRAM_TEMPLATE_VERSIONS: dict[Lang, str] = {"en": LIPOGRAM_TEMPLATE_VERSION, "de": "1"}
LIPOGRAM_LENGTH_TEMPLATE_VERSIONS: dict[Lang, str] = {
    "en": LIPOGRAM_LENGTH_TEMPLATE_VERSION,
    "de": "1",
}
CHRONOGRAM_TEMPLATE_VERSIONS: dict[Lang, str] = {"en": CHRONOGRAM_TEMPLATE_VERSION, "de": "1"}
VIGILANCE_TEMPLATE_VERSIONS: dict[Lang, str] = {"en": VIGILANCE_TEMPLATE_VERSION, "de": "1"}


def version_in(versions: dict[Lang, str], lang: Lang) -> str:
    """`versions`' entry for `lang`; `ValueError` for a language with no text."""
    version = versions.get(lang)
    if version is None:
        raise ValueError(f"no template version for language {lang!r}")
    return version


def turn_placeholder(lang: Lang) -> str:
    """`TURN_PLACEHOLDER` in `lang`."""
    text = TURN_PLACEHOLDER.get(lang)
    if text is None:
        raise ValueError(f"no turn placeholder for language {lang!r}")
    return text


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
    "de": (
        "Schreibe nur den Text selbst. Setze ihn in einen einzigen Codeblock mit drei Backticks "
        "(```), ohne etwas anderes in diesem Block."
    ),
}

#: The label over a transform's source block (spec D9).
_SOURCE_LABEL: dict[Lang, str] = {"en": "Source text:"}

#: A transform's repair feedback (ruling R73): no `expected` or `found` value, ever.
_TRANSFORM_FEEDBACK: dict[Lang, dict[str, str]] = {
    "en": {
        "lead": "A checker found that your text does not follow the rule. Revise it.",
        "score": "Score: {score:.3f} (1.000 means the rule is followed exactly).",
        "rule": "- rule {rule}",
        "offset": ", at character {offset} of your text, counting from 0",
        "times": " ({count} times, no position given)",
        "more": "... and {count} more",
    },
}

#: The wrapper line stating an instance's word floor (`levels`).
#: Numerals are named because they are the one plausible thing `levels.count_words` skips.
_WORD_FLOOR: dict[Lang, str] = {
    "en": "Write at least {floor} words (numerals do not count).",
    "de": "Schreibe mindestens {floor} Wörter (Ziffern zählen nicht als Wörter).",
}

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
    "de": {
        "lead": (
            "Ein Prüfprogramm hat festgestellt, dass dein Text die Vorgabe nicht erfüllt. "
            "Überarbeite ihn."
        ),
        "floor_lead": "Dein Text erfüllt die Vorgabe, ist aber zu kurz. Überarbeite ihn.",
        "score": "Punktzahl: {score:.3f} (1 bedeutet, dass die Vorgabe erfüllt ist).",
        "rule": "Regel {rule}",
        "found": "gefunden {found}",
        "expected": "erwartet {expected}",
        "offset": "bei Zeichen {offset} deines Textes, ab 0 gezählt",
        "more": "... und {count} weitere",
        "floor_found": "{words} Wörter",
        "floor_expected": "mindestens {floor} Wörter",
    },
}

#: The lines a length-ladder lipogram's feedback adds for an answer above its window's ceiling
#: (spec D11 §1); versioned by `LIPOGRAM_LENGTH_TEMPLATE_VERSION`, since that ladder is the only
#: suite with a ceiling that has repair rounds (the turns suite's windows have none, ruling
#: R119), so `FEEDBACK_TEMPLATE_VERSION` and every other feedback stay as they were.
_CEILING_FEEDBACK: dict[Lang, dict[str, str]] = {
    "en": {
        "ceiling_lead": "Your text meets the constraint but is too long. Revise it.",
        "ceiling_expected": "at most {ceiling} words",
    },
    "de": {
        "ceiling_lead": "Dein Text erfüllt die Vorgabe, ist aber zu lang. Überarbeite ihn.",
        "ceiling_expected": "höchstens {ceiling} Wörter",
    },
}

#: A composite's wrapper and feedback lines (spec D8); the floor line, the violation lines and
#: the fence instruction are the single row's.
_COMPOSITE: dict[Lang, dict[str, str]] = {
    "en": {
        "head": "Write one text that meets every one of the following {k} constraints at once.",
        "item": "{number}. {hint}",
        "lead": "A checker found that your text does not meet every constraint. Revise it.",
        "floor_lead": "Your text meets every constraint but is too short. Revise it.",
        "score": "Score: {score:.3f} (1.000 means every constraint is met).",
        "met": "Constraint {number}: met.",
        "unmet": "Constraint {number}: not met, score {score:.3f}.",
    },
}

#: The `count` and `blind` feedback lines (spec D11 §4), every suite's. `count` keeps each
#: suite's lead and score lines and gives one count line per rule in place of the violation
#: lines; `blind` is the one line below and the fence instruction, whatever the suite or the
#: failure (rulings R111, R112). Neither shows an offset, a found or an expected value.
_FEEDBACK_MODES: dict[Lang, dict[str, str]] = {
    "en": {
        "blind": (
            "A checker found that your text does not meet the task. Find what is wrong and "
            "revise it."
        ),
        "count_one": "- rule {rule}: 1 violation",
        "count_many": "- rule {rule}: {count} violations",
    },
    "de": {
        "blind": (
            "Ein Prüfprogramm hat festgestellt, dass dein Text die Aufgabe nicht erfüllt. Finde "
            "heraus, was falsch ist, und überarbeite ihn."
        ),
        "count_one": "- Regel {rule}: 1 Verstoß",
        "count_many": "- Regel {rule}: {count} Verstöße",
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
    "de": {
        "empty": (
            "Deine Antwort enthielt keinen Text zum Prüfen: Sie war leer, oder ihr Codeblock war "
            "es. Schreibe den Text noch einmal."
        ),
        "ambiguous": (
            "Deine Antwort konnte nicht geprüft werden, weil sie nicht genau einen Codeblock "
            "enthielt: Sie hatte mehr als einen oder einen, der nie geschlossen wurde. Schreibe "
            "den Text noch einmal."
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
    lang
    for lang in _FEEDBACK
    if lang in _FORMAT_FEEDBACK and lang in _FENCE_INSTRUCTION and lang in _FEEDBACK_MODES
)


def _fence_instruction(lang: Lang) -> str:
    instruction = _FENCE_INSTRUCTION.get(lang)
    if instruction is None:
        raise ValueError(f"no prompt wrapper for language {lang!r}")
    return instruction


def render_prompt(instance: Instance | Composite) -> str:
    """The row's template rendered with the instance's parameters, the word floor if the
    instance has one, then the fence instruction; a composite's wrapper for a composite."""
    if isinstance(instance, Composite):
        return _render_composite(instance)
    if instance.suite == "transforms":
        return _render_transform(instance)
    if instance.suite == "lipograms":
        return _render_lipogram(instance)
    if instance.suite == "chronogram":
        return _render_chronogram(instance)
    if instance.suite == "turns":
        return _render_turn(instance)
    if instance.suite == "positions":
        return _render_positions(instance)
    instruction = _fence_instruction(instance.lang)
    hint = render_hint(instance.procedure_id, instance.lang, instance.params)
    # A vigilance row states its floor as a floored pool row does (spec D11 §3, ruling R105).
    stated = instance.words if instance.suite == "vigilance" else instance.word_floor
    if stated is None:
        return f"{hint}\n\n{instruction}"
    return f"{hint}\n\n{_floor_line(instance.lang, stated)}\n\n{instruction}"


def _render_transform(instance: Instance) -> str:
    lang = instance.lang
    label = _SOURCE_LABEL.get(lang)
    if label is None:
        raise ValueError(f"no transform wrapper for language {lang!r}")
    task = render_hint(instance.procedure_id, lang, instance.params, suite="transforms")
    source = instance.params["source"]
    return f"{task}\n\n{label}\n```\n{source}\n```\n\n{_fence_instruction(lang)}"


def _render_lipogram(instance: Instance) -> str:
    """The size ladder's template stating the suite's floor, or the length ladder's stating a
    rung's window (spec D11 §1)."""
    ceiling = ceiling_words(instance)
    stated = {"words": floor_words(instance)}
    task = render_hint(
        instance.procedure_id,
        instance.lang,
        instance.params,
        suite="lipograms",
        stated=stated if ceiling is None else {**stated, "ceiling": ceiling},
        ladder=ladder_of(instance),
    )
    return f"{task}\n\n{_fence_instruction(instance.lang)}"


def _render_chronogram(instance: Instance) -> str:
    """The suite's template stating the year and the rung's floor (spec D11 §2)."""
    task = render_hint(
        instance.procedure_id,
        instance.lang,
        instance.params,
        suite="chronogram",
        stated={"words": instance.words},
    )
    return f"{task}\n\n{_fence_instruction(instance.lang)}"


def _render_turn(instance: Instance) -> str:
    """One turn of a conversation, or its control, from the suite's template for its part,
    naming the letters it states and its window (spec D11 §5)."""
    task = render_hint(
        instance.procedure_id,
        instance.lang,
        {"forbidden": stated_letters(instance)},
        suite="turns",
        stated={"words": turn_floor(instance), "ceiling": turn_ceiling(instance)},
        part=part_of(instance),
    )
    return f"{task}\n\n{_fence_instruction(instance.lang)}"


def _target_words(instance: Instance) -> tuple[str, ...]:
    """The words a positions instance's target spells: its draw redrawn from its seed and rung;
    `ValueError` if they do not spell the target (a fixture or edited instance has none)."""
    # By design, a version "3" instance re-rendered under new upstream word data fails here
    # loudly rather than naming other words: the redraw reads the current lexicon, and the
    # lexicon's SHA-256 in `positions.constants()` (the manifest's) pins the one it was drawn
    # from, so the positions snapshot fails on that data before any such run.
    target = str(instance.params["target"])
    words = (
        draw_target_words(len(target), instance.lang, instance.seed)
        if instance.seed is not None and len(target) in LENGTHS
        else ()
    )
    if "".join(words) != target:
        raise ValueError(f"{instance.procedure_id}: the target {target!r} is not the drawn words")
    return words


def _render_positions(instance: Instance) -> str:
    """The kind's template stating the target's words and letters (letter by letter) and its
    length (spec D11 §6; the words, spec D13, R154)."""
    task = render_hint(
        instance.procedure_id,
        instance.lang,
        instance.params,
        suite="positions",
        stated={
            "words": len(str(instance.params["target"])),
            "target_words": " ".join(_target_words(instance)),
        },
    )
    return f"{task}\n\n{_fence_instruction(instance.lang)}"


def _composite_text(lang: Lang) -> dict[str, str]:
    text = _COMPOSITE.get(lang)
    if text is None:
        raise ValueError(f"no composite wrapper for language {lang!r}")
    return text


def _floor_line(lang: Lang, floor: int) -> str:
    line = _WORD_FLOOR.get(lang)
    if line is None:
        raise ValueError(f"no word-floor wrapper for language {lang!r}")
    return line.format(floor=floor)


def _render_composite(composite: Composite) -> str:
    lang = composite.lang
    text = _composite_text(lang)
    instruction = _fence_instruction(lang)
    items = [
        text["item"].format(number=number, hint=render_hint(c.procedure_id, lang, c.params))
        for number, c in enumerate(composite.components, start=1)
    ]
    parts = [text["head"].format(k=composite.k), "\n".join(items)]
    if composite.word_floor is not None:
        parts.append(_floor_line(lang, composite.word_floor))
    return "\n\n".join([*parts, instruction])


def _quote(value: str) -> str:
    """One line whatever the value holds: newlines and quotes escaped, non-ASCII kept, and at
    most `MAX_FEEDBACK_VALUE_CHARS` characters of it."""
    if len(value) > MAX_FEEDBACK_VALUE_CHARS:
        value = value[:MAX_FEEDBACK_VALUE_CHARS] + "…"
    return json.dumps(value, ensure_ascii=False)


def _score(report: Report | Sequence[Report], length: LengthVerdict | None) -> float:
    """The bench's score to print: the checker's (a composite's: the product of its
    components'), times `min(1, words/floor)` with a floor. An unsatisfied score that would
    round to 1.000 prints as 0.999, so the feedback never tells the model its failed text is
    perfect."""
    reports = [report] if isinstance(report, Report) else list(report)
    score = math.prod(r.score for r in reports) * (1.0 if length is None else length.factor)
    satisfied = all(r.satisfied for r in reports) and (length is None or length.met)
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


def render_feedback(
    report: Report,
    lang: Lang,
    length: LengthVerdict | None = None,
    mode: FeedbackMode = "located",
) -> str:
    """The repair prompt for an answer the bench failed, from its `report` and its `length`
    verdict alone (ruling R31). A missed floor comes first, so the violation cap never hides it.
    `mode` `count` lists the rules counted in place of the violations, `blind` none of it
    (spec D11 §4).
    """
    text = _FEEDBACK.get(lang)
    if text is None:
        raise ValueError(f"no feedback template for language {lang!r}")
    if mode == "blind":
        return _blind_feedback(lang)
    instruction = _fence_instruction(lang)
    above = length is not None and length.above
    ceiling = _ceiling_text(lang) if above else {}
    lead = text["lead"] if not report.satisfied else ceiling.get("ceiling_lead", text["floor_lead"])
    lines = [lead, text["score"].format(score=_score(report, length))]
    if mode == "count":
        lines += _count_lines(lang, _rules(report), first=_length_rules(length))
        return "\n".join(lines) + f"\n\n{instruction}"
    if length is not None and above:
        lines.append(_ceiling_violation_line(length, text, ceiling))
    elif length is not None and not length.met:
        lines.append(_floor_violation_line(length, text))
    lines += _violation_lines(report, text)
    return "\n".join(lines) + f"\n\n{instruction}"


def _mode_text(lang: Lang) -> dict[str, str]:
    text = _FEEDBACK_MODES.get(lang)
    if text is None:
        raise ValueError(f"no count or blind feedback for language {lang!r}")
    return text


def _blind_feedback(lang: Lang) -> str:
    """The `blind` repair prompt (spec D11 §4, ruling R111): one line, whatever failed."""
    return f"{_mode_text(lang)['blind']}\n\n{_fence_instruction(lang)}"


def _rules(report: Report) -> list[str]:
    return [v.rule for v in report.violations]


def _length_rules(length: LengthVerdict | None) -> list[str]:
    """The bench's own rule for a missed window, as the located feedback lists it."""
    rule = None if length is None else length.rule
    return [] if rule is None else [rule]


def _count_lines(lang: Lang, rules: Iterable[str], first: Sequence[str] = ()) -> list[str]:
    """One line per rule with its number of violations: the bench's window rule `first` (so the
    cap never hides it), then the checker's rules sorted, so the order says nothing of where in
    the text a rule fired (spec D11 §4). At most `MAX_FEEDBACK_VIOLATIONS` lines, then the rest
    counted."""
    text = _mode_text(lang)
    counts = Counter(rules)
    ordered = [(rule, 1) for rule in first] + sorted(counts.items())
    lines = [
        text["count_one"].format(rule=rule)
        if count == 1
        else text["count_many"].format(rule=rule, count=count)
        for rule, count in ordered
    ]
    shown = lines[:MAX_FEEDBACK_VIOLATIONS]
    if hidden := len(lines) - len(shown):
        shown.append(_FEEDBACK[lang]["more"].format(count=hidden))
    return shown


def _ceiling_text(lang: Lang) -> dict[str, str]:
    text = _CEILING_FEEDBACK.get(lang)
    if text is None:
        raise ValueError(f"no word-ceiling feedback for language {lang!r}")
    return text


def _ceiling_violation_line(
    length: LengthVerdict, text: dict[str, str], ceiling: dict[str, str]
) -> str:
    """An answer above its window (spec D11 §1), as a missed floor's line reads."""
    above = Violation(
        rule=ABOVE_WORD_CEILING,
        found=text["floor_found"].format(words=length.words),
        expected=ceiling["ceiling_expected"].format(ceiling=length.ceiling),
    )
    return _violation_line(above, text)


def _floor_violation_line(length: LengthVerdict, text: dict[str, str]) -> str:
    floor = Violation(
        rule=BELOW_WORD_FLOOR,
        found=text["floor_found"].format(words=length.words),
        expected=text["floor_expected"].format(floor=length.floor),
    )
    return _violation_line(floor, text)


def _violation_lines(report: Report, text: dict[str, str]) -> list[str]:
    """One line per violation, at most `MAX_FEEDBACK_VIOLATIONS`, then the rest counted."""
    shown = report.violations[:MAX_FEEDBACK_VIOLATIONS]
    lines = [_violation_line(v, text) for v in shown]
    if hidden := len(report.violations) - len(shown):
        lines.append(text["more"].format(count=hidden))
    return lines


def render_composite_feedback(
    reports: Sequence[Report],
    lang: Lang,
    length: LengthVerdict | None = None,
    mode: FeedbackMode = "located",
) -> str:
    """The repair prompt for a composite answer the bench failed, from its components'
    `reports` (in component order) and its `length` verdict alone: the lead, the composite
    score, a missed floor, then each constraint by number, met or with its score and
    violations. `mode` `count` counts each constraint's violations per rule, still by number
    (ruling R112); `blind` names no constraint (spec D11 §4)."""
    text = _FEEDBACK.get(lang)
    if text is None:
        raise ValueError(f"no feedback template for language {lang!r}")
    composite = _composite_text(lang)
    if mode == "blind":
        return _blind_feedback(lang)
    instruction = _fence_instruction(lang)
    satisfied = all(r.satisfied for r in reports)
    lead = composite["floor_lead"] if satisfied else composite["lead"]
    lines = [lead, composite["score"].format(score=_score(reports, length))]
    if mode == "count":
        lines += _count_lines(lang, (), first=_length_rules(length))
    elif length is not None and not length.met:
        lines.append(_floor_violation_line(length, text))
    for number, report in enumerate(reports, start=1):
        if report.satisfied:
            lines.append(composite["met"].format(number=number))
            continue
        score = _score(report, None)
        lines.append(composite["unmet"].format(number=number, score=score))
        if mode == "count":
            lines += _count_lines(lang, _rules(report))
        else:
            lines += _violation_lines(report, text)
    return "\n".join(lines) + f"\n\n{instruction}"


def render_transform_feedback(report: Report, lang: Lang, mode: FeedbackMode = "located") -> str:
    """The repair prompt for a transform answer the bench failed (ruling R73): the lead, the
    score, then per violation its rule and, where the checker gives one, its character offset
    into the model's text; violations without an offset are one line per rule, counted. At most
    `MAX_FEEDBACK_VIOLATIONS` lines, the rest counted. Nothing a model could copy. `mode`
    `count` gives every rule counted and no offset, `blind` neither (spec D11 §4)."""
    text = _TRANSFORM_FEEDBACK.get(lang)
    if text is None:
        raise ValueError(f"no transform feedback for language {lang!r}")
    if mode == "blind":
        return _blind_feedback(lang)
    instruction = _fence_instruction(lang)
    if mode == "count":
        head = [text["lead"], text["score"].format(score=_score(report, None))]
        counted = _count_lines(lang, _rules(report))
        return "\n".join(head + counted) + f"\n\n{instruction}"
    unplaced: Counter[str] = Counter(v.rule for v in report.violations if v.offset is None)
    lines: list[str] = []
    listed: set[str] = set()
    for violation in report.violations:
        line = text["rule"].format(rule=violation.rule)
        if violation.offset is not None:
            line += text["offset"].format(offset=violation.offset)
        elif violation.rule in listed:
            continue
        else:
            listed.add(violation.rule)
            if (count := unplaced[violation.rule]) > 1:
                line += text["times"].format(count=count)
        lines.append(line)
    shown = lines[:MAX_FEEDBACK_VIOLATIONS]
    if hidden := len(lines) - len(shown):
        shown.append(text["more"].format(count=hidden))
    head = [text["lead"], text["score"].format(score=_score(report, None))]
    return "\n".join(head + shown) + f"\n\n{instruction}"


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
    leads = [
        text[key]
        for text in [*_FEEDBACK.values(), *_COMPOSITE.values()]
        for key in ("lead", "floor_lead")
    ]
    leads += [text["lead"] for text in _TRANSFORM_FEEDBACK.values()]
    leads += [text["ceiling_lead"] for text in _CEILING_FEEDBACK.values()]
    leads += [line for text in _FORMAT_FEEDBACK.values() for line in text.values()]
    leads += [text["blind"] for text in _FEEDBACK_MODES.values()]
    return any(prompt.startswith(lead + "\n") for lead in leads)
