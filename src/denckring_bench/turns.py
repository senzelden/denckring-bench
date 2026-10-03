"""The turns suite: forbidden letters that accumulate over one conversation (spec D11 §5).

A conversation is `TURNS` = 4 turns of one story. Turn t asks for `TURN_WORDS` to
`TURN_CEILING` (80 to 100) new words and forbids one more letter, naming only that letter: the
earlier ones are not restated. Turn t's answer is graded on its own text by the lipogram
suite's checker, `consonantal_lipogram`, with the first t letters (the cumulative set), and
against its window (the length ladder's ceiling machinery, `levels.length_verdict`). A
conversation passes when every turn does.

**The draw** is D10's at size 4: `lipograms.draw_letters` from the generator
`lipograms.lipogram_key(seed, 4, lang)`, so a conversation forbids exactly the size ladder's
4-letter set for the same instance seed, in draw order, and turn t's set is the first t letters.
The final set leaves at least `MIN_WORDS_LEFT` = 250 everyday words, so every earlier set does.

**The control** (`mint_control`) is one turn, minted from the same seed: the whole set at
`CONTROL_WORDS` = 4 x 80 = 320 words, in the length ladder's window [320, ceil(1.1 x 320)] =
[320, 352]. It asks for the conversation's length in one answer with every letter stated, so the
gap between the two is what the turns cost: retention of letters stated turns ago.

A conversation is an `Instance` with `turns` = 4 and the four letters; each of its turns is
built by `turn_instance` (its `turn` and the first `turn` letters) to render and grade that turn.
The control is an `Instance` with `turns` = 1.

**Proof (D4).** A witness per turn: the everyday words free of that turn's cumulative set, in an
order seeded from the instance and the turn, repeated to the turn's floor; and the control's at
its floor. Minting checks each with the checker and its window; a mismatch raises
`TurnsMismatch`, never a redraw.
"""

import hashlib
import json
import random
from itertools import cycle, islice
from typing import Any

from denckring import Lang, Report, check, get
from denckring.lang import get_pack

from denckring_bench.levels import count_words
from denckring_bench.lipograms import (
    LETTERS,
    MAX_ATTEMPTS,
    MIN_WORDS_LEFT,
    ceiling_of,
    draw_letters,
    free_words,
    lipogram_key,
)
from denckring_bench.lipograms import PROCEDURE_ID as LIPOGRAM_ID
from denckring_bench.lipograms import word_source as lexicon_word_source
from denckring_bench.mint import WORD_BAND, Instance, lexicon, placeholder_schemas
from denckring_bench.templates import TURN_PARTS, NoPromptTemplate, TurnPart
from denckring_bench.tiers import Exclusion, Row

#: The checker every turn and every control is graded by: the lipogram suite's.
PROCEDURE_ID = LIPOGRAM_ID

#: Turns per conversation, one letter added in each.
TURNS = 4

#: Each turn's window, in words: at least `TURN_WORDS`, at most `TURN_CEILING`.
TURN_WORDS = 80
TURN_CEILING = 100

#: The control's floor: a conversation's floor in one answer. Its ceiling is the length
#: ladder's, `lipograms.ceiling_of`.
CONTROL_WORDS = TURNS * TURN_WORDS


class TurnsMismatch(Exception):
    """A minted turn's or control's witness failed its checker or its window (spec D11 §5)."""


def constants() -> dict[str, Any]:
    """What a draw and its witnesses depend on beyond the code, for the version pin
    (`TURNS_TEMPLATE_VERSION`) and the manifest, the English lexicon's content included."""
    words = json.dumps(list(lexicon("en"))).encode()
    return {
        "lexicon_sha256": {"en": hashlib.sha256(words).hexdigest()},
        "procedure_id": PROCEDURE_ID,
        "letters": LETTERS,
        "min_words_left": MIN_WORDS_LEFT,
        "max_attempts": MAX_ATTEMPTS,
        "word_band": WORD_BAND,
        "turns": TURNS,
        "turn_words": TURN_WORDS,
        "turn_ceiling": TURN_CEILING,
        "control_words": CONTROL_WORDS,
        "control_ceiling": ceiling_of(CONTROL_WORDS),
    }


def word_source(lang: Lang) -> str:
    """Where a turns run's words come from, for its manifest: the lipogram suite's, the whole
    everyday lexicon (`mint.lexicon`)."""
    return lexicon_word_source(lang)


def turns_rows(lang: Lang) -> tuple[list[Row], list[Exclusion]]:
    """The suite's one row in `lang`, or none and why. Its existence proof is the witnesses,
    built per instance, so it is never external."""
    meta = get(PROCEDURE_ID).meta
    reason: str | None = None
    if lang not in meta.languages:
        reason = f"language: not offered in {lang}"
    elif missing := sorted(set(meta.requires) - get_pack(lang).capabilities):
        reason = f"missing_capability: pack lacks {', '.join(missing)}"
    else:
        try:
            for part in TURN_PARTS:
                placeholder_schemas(PROCEDURE_ID, lang, "turns", part=part)
        except NoPromptTemplate:
            reason = f"no_prompt_hint: no {lang} turns template"
    if reason is not None:
        return [], [Exclusion(procedure_id=PROCEDURE_ID, reason=reason)]
    return [Row(procedure_id=PROCEDURE_ID, family=str(meta.family), external_proof=False)], []


def draw(lang: Lang, seed: int) -> str:
    """The conversation's letters for `seed`, in the order the turns add them: D10's draw of
    `TURNS` letters (`lipograms.draw_letters`, `lipogram_key(seed, TURNS, lang)`)."""
    return draw_letters(random.Random(lipogram_key(seed, TURNS, lang)), TURNS, lang)


def _check_names(lang: Lang) -> None:
    for part in TURN_PARTS:
        names, _ = placeholder_schemas(PROCEDURE_ID, lang, "turns", part=part)
        if names != ("forbidden",):
            raise ValueError(f"{PROCEDURE_ID}: the turns {part} template states {names}")


def mint_conversation(lang: Lang, seed: int) -> Instance:
    """The conversation for `seed`: `TURNS` turns, each turn's witness proven."""
    _check_names(lang)
    instance = Instance(
        procedure_id=PROCEDURE_ID,
        lang=lang,
        params={"forbidden": draw(lang, seed)},
        seed=seed,
        origin="minted",
        suite="turns",
        words=TURN_WORDS,
        turns=TURNS,
    )
    for turn in range(1, TURNS + 1):
        prove(turn_instance(instance, turn))
    return instance


def mint_control(lang: Lang, seed: int) -> Instance:
    """The control for `seed`: one turn, the conversation's whole set at `CONTROL_WORDS` words,
    its witness proven."""
    _check_names(lang)
    instance = Instance(
        procedure_id=PROCEDURE_ID,
        lang=lang,
        params={"forbidden": draw(lang, seed)},
        seed=seed,
        origin="minted",
        suite="turns",
        words=CONTROL_WORDS,
        turns=1,
    )
    prove(instance)
    return instance


def is_conversation(instance: Instance) -> bool:
    """A turns instance of more than one turn, not one turn built from it."""
    return instance.suite == "turns" and instance.turn is None and (instance.turns or 0) > 1


def is_control(instance: Instance) -> bool:
    """A turns instance of one turn: a conversation's control."""
    return instance.suite == "turns" and instance.turns == 1


def turn_instance(conversation: Instance, turn: int) -> Instance:
    """Turn `turn` (from 1) of `conversation`: its first `turn` letters, the set the turn is
    graded with, and the conversation's floor."""
    if not is_conversation(conversation):
        raise ValueError("only a conversation has turns")
    assert conversation.turns is not None  # a conversation's
    if not 1 <= turn <= conversation.turns:
        raise ValueError(f"turn {turn} of a {conversation.turns}-turn conversation")
    letters = conversation.params["forbidden"][:turn]
    return conversation.model_copy(update={"params": {"forbidden": letters}, "turn": turn})


def turn_number(instance: Instance) -> int | None:
    """Which turn of a conversation `instance` stands for; `None` for any other instance."""
    return instance.turn if instance.suite == "turns" else None


def part_of(instance: Instance) -> TurnPart:
    """The template a turns instance renders: a control's, a conversation's first turn's, or
    a later turn's. A conversation itself renders turn by turn (`turn_instance`)."""
    if is_control(instance):
        return "control"
    if instance.suite != "turns" or instance.turn is None:
        raise ValueError("a conversation renders turn by turn; build each with turn_instance")
    return "opening" if instance.turn == 1 else "continuation"


def stated_letters(instance: Instance) -> str:
    """The letters a turns prompt names: a later turn only the letter it adds (spec D11 §5),
    the opening and the control their whole set."""
    forbidden = str(instance.params["forbidden"])
    return forbidden[-1] if part_of(instance) == "continuation" else forbidden


def floor_words(instance: Instance) -> int:
    """The floor a turns answer is held to: a turn's `TURN_WORDS`, a control's
    `CONTROL_WORDS` (the instance's `words`)."""
    if instance.words is None:
        raise ValueError("a turns instance has a floor")
    return instance.words


def ceiling_words(instance: Instance) -> int:
    """The ceiling a turns answer is held to: a turn's `TURN_CEILING`, a control's the length
    ladder's, `ceil(1.1 x CONTROL_WORDS)`."""
    floor = floor_words(instance)
    return ceiling_of(floor) if is_control(instance) else TURN_CEILING


def letter_report(text: str, letters: str, lang: Lang) -> Report:
    """`text` checked for `letters` alone by the suite's checker: its `forbidden_letter` hits
    and `letters` metric, as D10 counts them, for the retention metrics."""
    return check(PROCEDURE_ID, text, lang=lang, forbidden=letters)


def witness(instance: Instance) -> str:
    """The construction for one turn or a control: the everyday words free of its set, in an
    order seeded from the instance and its part and turn, repeated to its floor,
    single-spaced."""
    forbidden = str(instance.params["forbidden"])
    words = list(free_words(forbidden, instance.lang))
    if instance.seed is None or not words:
        raise TurnsMismatch(f"{forbidden!r}: no seed or no free words to build a witness from")
    key = lipogram_key(instance.seed, TURNS, instance.lang)
    rng = random.Random(f"{key}:turns:{part_of(instance)}:{instance.turn}:witness")
    rng.shuffle(words)
    return " ".join(islice(cycle(words), floor_words(instance)))


def prove(instance: Instance) -> str:
    """`witness(instance)`, checked by the checker with its set and by its window;
    `TurnsMismatch` if not."""
    text = witness(instance)
    report = check(instance.procedure_id, text, lang=instance.lang, **instance.params)
    words = count_words(text, instance.lang)
    if not report.satisfied or not floor_words(instance) <= words <= ceiling_words(instance):
        raise TurnsMismatch(
            f"{instance.params['forbidden']!r} (seed {instance.seed}, {part_of(instance)}): the "
            f"witness scores {report.score:.3f} with {words} words: {report.violations[:3]}"
        )
    return text
