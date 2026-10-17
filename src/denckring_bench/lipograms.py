"""The lipogram suite: write a passage that never uses a drawn set of letters (spec D10).

A lipogram instance is `consonantal_lipogram` with `forbidden` set to 1 to 4 letters (`SIZES`;
the set size is the rung), drawn without replacement from the nine commonest English letters
(`LETTERS`, vowels included; another language's nine, `letters_for`) and kept in draw order.
A set is redrawn from the same generator while it leaves fewer than `MIN_WORDS_LEFT` words of
the everyday lexicon (`mint.lexicon`: `graded_words()`, band <= `WORD_BAND`, ASCII lower-case)
free of every forbidden letter; the floor is a writability proxy, not a proof. After
`MAX_ATTEMPTS` draws below it, minting raises `NoLipogramDraw`.

The generator is the suite's own (`lipogram_key`), keyed by seed, size and language, so a
lipogram draw never shares a stream with a constraints or transform row, nor one rung with
another.

The prompt asks for at least `LIPOGRAM_WORDS` words: a floor the suite states itself (the
template's `{words}`, a suite placeholder, `templates.SUITE_PLACEHOLDERS`), not a checker
parameter and not the levels' `WORD_FLOORS`, since the suite is not levelled.

**The length ladder** (spec D11 §1, `--ladder length`). Two-letter sets drawn as D10 draws its
two-letter rung (`draw_letters`, the generator `lipogram_key(seed, 2, lang)`), at each of
`LENGTHS` words, each answer held to the window [W, `ceiling_of(W)`] = [W, ceil(1.1 W)]. The
generator does not depend on W, so one instance seed forbids the same set at every length: the
rungs are paired, and length is the only thing that varies between them (ruling R95). A
length-ladder instance carries its W (`Instance.words`); its template is the ladder's own
(`data/lipograms-length.<lang>.toml`), stating the window.

**Proof (D4).** A construction (`witness`): the lexicon's words free of the set, shuffled by a
generator seeded from the instance and repeated in that order to `LIPOGRAM_WORDS` words (a
length rung's W). Minting checks it passes the checker and the floor (and a rung's ceiling); a
mismatch raises `LipogramMismatch`, never a redraw.
"""

import hashlib
import json
import random
from itertools import cycle, islice
from typing import Any

from denckring import Lang, check, get, get_pack

from denckring_bench.levels import count_words
from denckring_bench.mint import (
    LEXICON_LENGTHS,
    WORD_BAND,
    Instance,
    lexicon,
    lexicon_source,
    placeholder_schemas,
)
from denckring_bench.templates import Ladder, NoPromptTemplate
from denckring_bench.tiers import Exclusion, Row

#: The checker every lipogram instance is graded by.
PROCEDURE_ID = "consonantal_lipogram"

#: The rungs: how many letters an instance forbids.
SIZES: tuple[int, ...] = (1, 2, 3, 4)

#: The letters a set is drawn from: the nine commonest in English, vowels included.
LETTERS = "etaoinshr"

#: Each language's letters a set is drawn from (R191): the nine commonest in its letter table
#: (`letters.letter_frequencies`, a test holds both). German's are Beutelspacher's nine in his
#: own order, where ß is a letter apart; the table adds ß to s, which moves s above i but leaves
#: the set as it is.
LETTERS_BY_LANG: dict[Lang, str] = {"en": LETTERS, "de": "enisratdh"}

#: A drawn set must leave at least this many everyday words to write with.
MIN_WORDS_LEFT = 250

#: The word floor every lipogram prompt states, and its witness meets.
LIPOGRAM_WORDS = 150

#: The length ladder's rungs (spec D11 §1): each a window's floor W, in words.
LENGTHS: tuple[int, ...] = (75, 150, 300, 600)

#: How many letters a length-ladder instance forbids: D10's two-letter rung.
LENGTH_SET_SIZE = 2

#: A window's ceiling in tenths of its floor: ceil(1.1 W), counted in integers so that 150
#: gives 165, not the 166 that `math.ceil(1.1 * 150)` gives.
CEILING_TENTHS = 11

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


def letters_for(lang: Lang) -> str:
    """The letters a lipogram set in `lang` is drawn from; `ValueError` for a language without
    them."""
    if (letters := LETTERS_BY_LANG.get(lang)) is None:
        raise ValueError(f"no lipogram letters for {lang!r}")
    return letters


def drawing_constants(lang: Lang = "en") -> dict[str, Any]:
    """What the draws in `lang` depend on beyond the code, for the version pin
    (`LIPOGRAM_TEMPLATE_VERSION`), that language's lexicon's content included. English's are
    what they were before German (R188)."""
    return {
        "lexicon_sha256": {lang: lexicon_digest(lang)},
        "procedure_id": PROCEDURE_ID,
        "sizes": list(SIZES),
        "letters": letters_for(lang),
        "min_words_left": MIN_WORDS_LEFT,
        "lipogram_words": LIPOGRAM_WORDS,
        "max_attempts": MAX_ATTEMPTS,
        "word_band": WORD_BAND,
    }


def ceiling_of(words: int) -> int:
    """The ceiling of the window that starts at `words`: ceil(1.1 * words), in integers."""
    return -(-CEILING_TENTHS * words // 10)


def length_constants(lang: Lang = "en") -> dict[str, Any]:
    """What a length-ladder draw depends on beyond the code: D10's drawing constants (the
    lexicon's content included) and the ladder's own, for the length ladder's version pin
    (`LIPOGRAM_LENGTH_TEMPLATE_VERSION`) and its manifest."""
    return {
        **drawing_constants(lang),
        "lengths": list(LENGTHS),
        "length_set_size": LENGTH_SET_SIZE,
        "ceiling_tenths": CEILING_TENTHS,
    }


def ladder_constants(ladder: Ladder, lang: Lang = "en") -> dict[str, Any]:
    """The constants a run in `lang` on `ladder` records (`Manifest.lipogram_constants`)."""
    return drawing_constants(lang) if ladder == "size" else length_constants(lang)


def floor_words(instance: Instance) -> int:
    """The floor a lipogram answer is held to: a length rung's W, else `LIPOGRAM_WORDS`."""
    return LIPOGRAM_WORDS if instance.words is None else instance.words


def ceiling_words(instance: Instance) -> int | None:
    """The ceiling a lipogram answer is held to: a length rung's, else none."""
    return None if instance.words is None else ceiling_of(instance.words)


def ladder_of(instance: Instance) -> Ladder:
    """The ladder a lipogram instance belongs to: `length` when it carries a rung. Any other
    instance is refused: a chronogram carries a rung too (`words`), but no ladder."""
    if instance.suite != "lipograms":
        raise ValueError(f"only a lipogram instance has a ladder, not a {instance.suite} one")
    return "size" if instance.words is None else "length"


def word_source(lang: Lang) -> str:
    """Where a lipogram run's words come from, for its manifest: the whole everyday lexicon
    (`mint.lexicon`, every length), which the draw's floor and the witness read."""
    low, high = LEXICON_LENGTHS
    return f"{lexicon_source(lang)}:band<={WORD_BAND}:len{low}-{high}:ascii-lower"


def lipogram_rows(lang: Lang, ladder: Ladder = "size") -> tuple[list[Row], list[Exclusion]]:
    """The suite's one row in `lang` on `ladder`, or none and why (spec D10). Its existence
    proof is the witness, built per instance, so it is never external."""
    meta = get(PROCEDURE_ID).meta
    reason: str | None = None
    if lang not in meta.languages:
        reason = f"language: not offered in {lang}"
    elif missing := sorted(set(meta.requires) - get_pack(lang).capabilities):
        reason = f"missing_capability: pack lacks {', '.join(missing)}"
    else:
        try:
            placeholder_schemas(PROCEDURE_ID, lang, "lipograms", ladder)
        except NoPromptTemplate:
            reason = f"no_prompt_hint: no {lang} lipogram template"
            reason += " for the length ladder" if ladder == "length" else ""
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
    """`size` distinct letters of `letters_for(lang)` in draw order, redrawn while they leave
    fewer than `MIN_WORDS_LEFT` everyday words; `NoLipogramDraw` after `MAX_ATTEMPTS` such draws."""
    if size not in SIZES:
        raise ValueError(f"a lipogram forbids one of {SIZES} letters, not {size}")
    pool = letters_for(lang)
    for _ in range(MAX_ATTEMPTS):
        letters = "".join(rng.sample(pool, size))
        if words_left(letters, lang) >= MIN_WORDS_LEFT:
            return letters
    raise NoLipogramDraw(
        f"{MAX_ATTEMPTS} draws of {size} letters from {pool!r} each left fewer than "
        f"{MIN_WORDS_LEFT} everyday {lang} words"
    )


def mint_lipogram(size: int, lang: Lang, seed: int) -> Instance:
    """The lipogram instance forbidding `size` letters for `seed`, proven by its witness.

    Its parameters are exactly its template's placeholders (the suite's own `{words}` aside);
    anything else is a bench bug and raises.
    """
    return _mint(size, lang, seed, None)


def mint_length_lipogram(words: int, lang: Lang, seed: int) -> Instance:
    """The length ladder's instance at the rung `words` for `seed` (spec D11 §1): the set D10
    draws for `seed` at two letters, whatever `words` is (ruling R95), held to the window
    [words, `ceiling_of(words)`] and proven by its witness."""
    if words not in LENGTHS:
        raise ValueError(f"a length rung is one of {LENGTHS} words, not {words}")
    return _mint(LENGTH_SET_SIZE, lang, seed, words)


def _mint(size: int, lang: Lang, seed: int, words: int | None) -> Instance:
    ladder: Ladder = "size" if words is None else "length"
    names, _ = placeholder_schemas(PROCEDURE_ID, lang, "lipograms", ladder)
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
        words=words,
    )
    prove(instance)
    return instance


def witness(instance: Instance) -> str:
    """D10's construction: the everyday words free of the set, in an order seeded from the
    instance, repeated to its floor (`floor_words`: `LIPOGRAM_WORDS`, or a length rung's W),
    single-spaced. A length rung's witness is a prefix of a longer rung's for the same seed."""
    forbidden = instance.params["forbidden"]
    words = list(free_words(forbidden, instance.lang))
    if instance.seed is None or not words:
        raise LipogramMismatch(f"{forbidden!r}: no seed or no free words to build a witness from")
    rng = random.Random(f"{lipogram_key(instance.seed, len(forbidden), instance.lang)}:witness")
    rng.shuffle(words)
    return " ".join(islice(cycle(words), floor_words(instance)))


def prove(instance: Instance) -> str:
    """`witness(instance)`, checked by the checker and the floor (and a length rung's ceiling);
    `LipogramMismatch` if not."""
    text = witness(instance)
    report = check(instance.procedure_id, text, lang=instance.lang, **instance.params)
    words = count_words(text, instance.lang)
    ceiling = ceiling_words(instance)
    above = ceiling is not None and words > ceiling
    if not report.satisfied or words < floor_words(instance) or above:
        raise LipogramMismatch(
            f"{instance.params['forbidden']!r} (seed {instance.seed}): the witness scores "
            f"{report.score:.3f} with {words} words: {report.violations[:3]}"
        )
    return text
