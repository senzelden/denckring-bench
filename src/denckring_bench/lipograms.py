"""The lipogram suite: write a passage that never uses a drawn set of letters (spec D10).

A lipogram instance is `consonantal_lipogram` with `forbidden` set to 1 to 4 letters (`SIZES`;
the set size is the rung), drawn without replacement from the nine commonest English letters
(`LETTERS`, vowels included) and kept in draw order. A set is redrawn from the same generator
while it leaves fewer than `MIN_WORDS_LEFT` words of the everyday lexicon (`mint.lexicon`:
`graded_words()`, band <= `WORD_BAND`, ASCII lower-case) free of every forbidden letter; the
floor is a writability proxy, not a proof. After `MAX_ATTEMPTS` draws below it, minting raises
`NoLipogramDraw`.

The generator is the suite's own (`lipogram_key`), keyed by seed, size and language, so a
lipogram draw never shares a stream with a constraints or transform row, nor one rung with
another.

The prompt asks for at least `LIPOGRAM_WORDS` words: a floor the suite states itself (the
template's `{words}`, a suite placeholder, `templates.SUITE_PLACEHOLDERS`), not a checker
parameter and not the levels' `WORD_FLOORS`, since the suite is not levelled.

**Proof (D4).** A construction (`witness`): the lexicon's words free of the set, shuffled by a
generator seeded from the instance and repeated in that order to `LIPOGRAM_WORDS` words. Minting
checks it passes the checker and the floor; a mismatch raises `LipogramMismatch`, never a
redraw.
"""

import hashlib
import json
import random
from itertools import cycle, islice
from typing import Any

from denckring import check
from denckring.core.protocol import Lang
from denckring.core.registry import get
from denckring.lang import get_pack

from denckring_bench.levels import count_words
from denckring_bench.mint import (
    LEXICON_LENGTHS,
    WORD_BAND,
    Instance,
    distributions,
    lexicon,
    placeholder_schemas,
)
from denckring_bench.templates import NoPromptTemplate
from denckring_bench.tiers import Exclusion, Row

#: The checker every lipogram instance is graded by.
PROCEDURE_ID = "consonantal_lipogram"

#: The rungs: how many letters an instance forbids.
SIZES: tuple[int, ...] = (1, 2, 3, 4)

#: The letters a set is drawn from: the nine commonest in English, vowels included.
LETTERS = "etaoinshr"

#: A drawn set must leave at least this many everyday words to write with.
MIN_WORDS_LEFT = 250

#: The word floor every lipogram prompt states, and its witness meets.
LIPOGRAM_WORDS = 150

#: Draws below `MIN_WORDS_LEFT` before minting gives up.
MAX_ATTEMPTS = 100

#: The checker's rule for one forbidden letter in the text: a run's `mean_forbidden_hits`
#: counts these (a test holds it to the installed checker).
FORBIDDEN_LETTER = "forbidden_letter"


class NoLipogramDraw(RuntimeError):
    """`MAX_ATTEMPTS` draws all left fewer than `MIN_WORDS_LEFT` everyday words."""


class LipogramMismatch(Exception):
    """A minted instance's witness failed its checker or the floor (spec D10)."""


def lexicon_digest(lang: Lang) -> str:
    """The SHA-256 of the everyday lexicon the draw and the witness read, so a change in the
    upstream word data changes the pinned constants and cues a version bump."""
    return hashlib.sha256(json.dumps(list(lexicon(lang))).encode()).hexdigest()


def drawing_constants() -> dict[str, Any]:
    """What the draws depend on beyond the code, for the version pin
    (`LIPOGRAM_TEMPLATE_VERSION`), the English lexicon's content included."""
    return {
        "lexicon_sha256": {"en": lexicon_digest("en")},
        "procedure_id": PROCEDURE_ID,
        "sizes": list(SIZES),
        "letters": LETTERS,
        "min_words_left": MIN_WORDS_LEFT,
        "lipogram_words": LIPOGRAM_WORDS,
        "max_attempts": MAX_ATTEMPTS,
        "word_band": WORD_BAND,
    }


def word_source(lang: Lang) -> str:
    """Where a lipogram run's words come from, for its manifest: the whole everyday lexicon
    (`mint.lexicon`, every length), which the draw's floor and the witness read."""
    low, high = LEXICON_LENGTHS
    return f"{distributions(lang)}:graded_words:band<={WORD_BAND}:len{low}-{high}:ascii-lower"


def lipogram_rows(lang: Lang) -> tuple[list[Row], list[Exclusion]]:
    """The suite's one row in `lang`, or none and why (spec D10). Its existence proof is the
    witness, built per instance, so it is never external."""
    meta = get(PROCEDURE_ID).meta
    reason: str | None = None
    if lang not in meta.languages:
        reason = f"language: not offered in {lang}"
    elif missing := sorted(set(meta.requires) - get_pack(lang).capabilities):
        reason = f"missing_capability: pack lacks {', '.join(missing)}"
    else:
        try:
            placeholder_schemas(PROCEDURE_ID, lang, "lipograms")
        except NoPromptTemplate:
            reason = f"no_prompt_hint: no {lang} lipogram template"
    if reason is not None:
        return [], [Exclusion(procedure_id=PROCEDURE_ID, reason=reason)]
    return [Row(procedure_id=PROCEDURE_ID, family=str(meta.family), external_proof=False)], []


def free_words(letters: str, lang: Lang) -> tuple[str, ...]:
    """The everyday lexicon's words that hold none of `letters`, sorted."""
    banned = set(letters)
    return tuple(w for w in lexicon(lang) if not banned & set(w))


def words_left(letters: str, lang: Lang) -> int:
    """How many everyday lexicon words hold none of `letters`."""
    return len(free_words(letters, lang))


def lipogram_key(seed: int, size: int, lang: Lang) -> str:
    """The string a lipogram draw's generator is seeded with: no procedure id is `lipograms`,
    so it never equals a row's key (`mint.rng_key`)."""
    return f"{seed}:lipograms:{size}:{lang}"


def draw_letters(rng: random.Random, size: int, lang: Lang) -> str:
    """`size` distinct letters of `LETTERS` in draw order, redrawn while they leave fewer than
    `MIN_WORDS_LEFT` everyday words; `NoLipogramDraw` after `MAX_ATTEMPTS` such draws."""
    if size not in SIZES:
        raise ValueError(f"a lipogram forbids one of {SIZES} letters, not {size}")
    for _ in range(MAX_ATTEMPTS):
        letters = "".join(rng.sample(LETTERS, size))
        if words_left(letters, lang) >= MIN_WORDS_LEFT:
            return letters
    raise NoLipogramDraw(
        f"{MAX_ATTEMPTS} draws of {size} letters from {LETTERS!r} each left fewer than "
        f"{MIN_WORDS_LEFT} everyday {lang} words"
    )


def mint_lipogram(size: int, lang: Lang, seed: int) -> Instance:
    """The lipogram instance forbidding `size` letters for `seed`, proven by its witness.

    Its parameters are exactly its template's placeholders (the suite's own `{words}` aside);
    anything else is a bench bug and raises.
    """
    names, _ = placeholder_schemas(PROCEDURE_ID, lang, "lipograms")
    params = {"forbidden": draw_letters(random.Random(lipogram_key(seed, size, lang)), size, lang)}
    if set(names) != set(params):
        raise ValueError(f"{PROCEDURE_ID}: drawn {sorted(params)}, its template states {names}")
    instance = Instance(
        procedure_id=PROCEDURE_ID,
        lang=lang,
        params=params,
        seed=seed,
        origin="minted",
        suite="lipograms",
    )
    prove(instance)
    return instance


def witness(instance: Instance) -> str:
    """D10's construction: the everyday words free of the set, in an order seeded from the
    instance, repeated to `LIPOGRAM_WORDS` words, single-spaced."""
    forbidden = instance.params["forbidden"]
    words = list(free_words(forbidden, instance.lang))
    if instance.seed is None or not words:
        raise LipogramMismatch(f"{forbidden!r}: no seed or no free words to build a witness from")
    rng = random.Random(f"{lipogram_key(instance.seed, len(forbidden), instance.lang)}:witness")
    rng.shuffle(words)
    return " ".join(islice(cycle(words), LIPOGRAM_WORDS))


def prove(instance: Instance) -> str:
    """`witness(instance)`, checked by the checker and the floor; `LipogramMismatch` if not."""
    text = witness(instance)
    report = check(instance.procedure_id, text, lang=instance.lang, **instance.params)
    words = count_words(text, instance.lang)
    if not report.satisfied or words < LIPOGRAM_WORDS:
        raise LipogramMismatch(
            f"{instance.params['forbidden']!r} (seed {instance.seed}): the witness scores "
            f"{report.score:.3f} with {words} words: {report.violations[:3]}"
        )
    return text
