"""The word-positions suite: telestich against acrostic, by word (spec D11 §6).

An instance is `telestich` or `acrostic` (the kind) with `unit="word"` and a target of 40 or 60
letters (`LENGTHS`, the rung): the text must have exactly as many words as the target has
letters, the last (telestich) or first (acrostic) letter of the i-th word being the target's
i-th letter. The installed checkers read a word as `LanguagePack.word_spans` does: a run of
letters, an apostrophe between letters keeping it one word; hyphens, dashes, digits and every
other mark end it. Case and accents are folded. Too few or too many words fail
(`missing_unit`, `extra_unit`), and so does a wrong letter (`wrong_letter`).

**The draw.** A kind's letters are those with at least `MIN_WORDS` = 9 everyday lexicon words
ending (telestich) or beginning (acrostic) with them (`eligible_letters`); the letters eligible
for both kinds are `shared_letters` (ruling R132). A target is a sequence of real words (spec
D13, R154): the lexicon words spelled only with shared letters (`target_word_pool`), drawn
uniformly among those that still fit, from the suite's own generator (`positions_key`), until
their letters total exactly the rung. The checker's `target` is those words' letters joined; the
prompt also shows the words (`{target_words}`). The generator is keyed by seed and language but
neither by kind nor by length, so one seed gives both kinds the same target, and the gap
between them is the position's alone; the words of the 40-letter target are the first words of
the 60-letter one (paired rungs, as R95).

**Proof (D4).** A construction (`witness`): one eligible word per target letter, each chosen by
a generator keyed on the instance among the lexicon words with that letter in the kind's
position, single-spaced; minting checks it with the checker (`PositionsMismatch`, never a
redraw). The words are chosen in target order, so a 40-letter witness is the prefix of the
60-letter one at the same seed.
"""

import hashlib
import json
import random
from functools import cache
from typing import Any

from denckring import Lang, check, get, get_pack

from denckring_bench.lipograms import word_source as lexicon_word_source
from denckring_bench.mint import WORD_BAND, Instance, lexicon, placeholder_schemas
from denckring_bench.templates import NoPromptTemplate
from denckring_bench.tiers import Exclusion, Row

#: The suite's kinds, in plan order: the word-final reading first, as the spec names them.
KINDS: tuple[str, ...] = ("telestich", "acrostic")

#: The target lengths, in letters (and so the words an answer has): the rungs.
LENGTHS: tuple[int, ...] = (40, 60)

#: The shortest word a target is drawn from, in letters: one- and two-letter lexicon entries
#: (articles, abbreviations) would crowd a target's tail and read as noise (spec D13, R154).
MIN_TARGET_WORD = 3

#: What carries a letter: the checkers' `unit`.
UNIT = "word"

#: A letter is drawn only if at least this many lexicon words carry it in the kind's position.
MIN_WORDS = 9

#: Which letter of a word each kind reads: the checkers' own (`Acrostic.letter_index`).
POSITION: dict[str, int] = {"telestich": -1, "acrostic": 0}


class NoPositionsDraw(RuntimeError):
    """No letter has `MIN_WORDS` lexicon words in the kind's position."""


class PositionsMismatch(Exception):
    """A minted instance's witness failed its checker (spec D11 §6)."""


@cache
def positional_words(kind: str, lang: Lang) -> dict[str, tuple[str, ...]]:
    """The everyday lexicon's words by the letter the kind reads (the last for telestich, the
    first for acrostic), each letter's sorted, letters in alphabet order."""
    index = POSITION[kind]
    out: dict[str, list[str]] = {}
    for word in lexicon(lang):
        out.setdefault(word[index], []).append(word)
    alphabet = get_pack(lang).alphabet()
    return {c: tuple(sorted(out[c])) for c in alphabet if c in out}


def eligible_letters(kind: str, lang: Lang) -> tuple[str, ...]:
    """The letters with at least `MIN_WORDS` lexicon words in the kind's position, in alphabet
    order: the letters a target of that kind is drawn from."""
    return tuple(c for c, words in positional_words(kind, lang).items() if len(words) >= MIN_WORDS)


def shared_letters(lang: Lang) -> tuple[str, ...]:
    """The letters eligible for every kind, in alphabet order: the letters a target is drawn
    from (ruling R132)."""
    sets = [set(eligible_letters(kind, lang)) for kind in KINDS]
    return tuple(c for c in get_pack(lang).alphabet() if all(c in found for found in sets))


def constants() -> dict[str, Any]:
    """What a draw and its witness depend on beyond the code, for the version pin
    (`POSITIONS_TEMPLATE_VERSION`) and the manifest, the English lexicon's content included."""
    words = json.dumps(list(lexicon("en"))).encode()
    return {
        "lexicon_sha256": {"en": hashlib.sha256(words).hexdigest()},
        "kinds": list(KINDS),
        "lengths": list(LENGTHS),
        "unit": UNIT,
        "min_words": MIN_WORDS,
        "draw": "lexicon words spelled with shared letters, uniformly among those that fit, to "
        "exactly each rung, one generator per seed",
        "min_target_word": MIN_TARGET_WORD,
        "pool_size": {"en": len(target_word_pool("en"))},
        "letters": {"en": "".join(shared_letters("en"))},
        "position": POSITION,
        "word_band": WORD_BAND,
    }


def word_source(lang: Lang) -> str:
    """Where a positions run's words come from, for its manifest: the whole everyday lexicon
    (`mint.lexicon`), which the eligible letters and the witnesses read."""
    return lexicon_word_source(lang)


def positions_rows(lang: Lang) -> tuple[list[Row], list[Exclusion]]:
    """The suite's rows in `lang`, in `KINDS` order, and the ones it cannot run, with why. Each
    row's existence proof is its witness, built per instance, so it is never external."""
    rows: list[Row] = []
    excluded: list[Exclusion] = []
    pack = get_pack(lang)
    for pid in KINDS:
        meta = get(pid).meta
        reason: str | None = None
        if lang not in meta.languages:
            reason = f"language: not offered in {lang}"
        elif missing := sorted(set(meta.requires) - pack.capabilities):
            reason = f"missing_capability: pack lacks {', '.join(missing)}"
        else:
            try:
                placeholder_schemas(pid, lang, "positions")
            except NoPromptTemplate:
                reason = f"no_prompt_hint: no {lang} positions template"
        if reason is not None:
            excluded.append(Exclusion(procedure_id=pid, reason=reason))
        else:
            rows.append(Row(procedure_id=pid, family=str(meta.family), external_proof=False))
    return rows, excluded


def positions_key(seed: int, lang: Lang) -> str:
    """The string a target draw's generator is seeded with: no procedure id is `positions`, so
    it never equals a row's key (`mint.rng_key`); neither the kind (one target for both,
    ruling R132) nor the length (paired rungs) is in it."""
    return f"{seed}:positions:{lang}"


def witness_key(seed: int, kind: str, lang: Lang) -> str:
    """The string a witness's generator is seeded with: per kind, since each kind's words
    differ."""
    return f"{seed}:positions:{kind}:{lang}:witness"


def target_word_pool(lang: Lang) -> tuple[str, ...]:
    """The everyday lexicon's words of at least `MIN_TARGET_WORD` letters spelled only with
    `shared_letters`, sorted: what a target is drawn from (spec D13, R154)."""
    letters = set(shared_letters(lang))
    return tuple(
        sorted(w for w in lexicon(lang) if len(w) >= MIN_TARGET_WORD and set(w) <= letters)
    )


def _fill(rng: random.Random, total: int, by_length: dict[int, tuple[str, ...]]) -> list[str]:
    """Words drawn uniformly among those that can still be completed, totalling exactly `total`
    letters: a word is chosen only if the remainder it leaves is 0 or a sum of the pool's word
    lengths, so the draw never stalls and never overshoots."""
    reachable = [True] + [False] * total
    for left in range(1, total + 1):
        reachable[left] = any(n <= left and reachable[left - n] for n in by_length)
    if not reachable[total]:
        raise NoPositionsDraw(f"no words of lengths {sorted(by_length)} total {total} letters")
    words: list[str] = []
    left = total
    while left:
        fits = [w for n, ws in by_length.items() if n <= left and reachable[left - n] for w in ws]
        word = rng.choice(fits)
        words.append(word)
        left -= len(word)
    return words


def draw_target_words(length: int, lang: Lang, seed: int) -> tuple[str, ...]:
    """The target's words at the rung `length`: words totalling exactly `min(LENGTHS)` letters,
    then words totalling the next rung's remainder, so a shorter rung's words are the longer
    rung's prefix; `NoPositionsDraw` if the pool is empty."""
    if length not in LENGTHS:
        raise ValueError(f"a positions rung is one of {LENGTHS} letters, not {length}")
    pool = target_word_pool(lang)
    if not pool:
        raise NoPositionsDraw(f"no {lang} lexicon word is spelled with shared letters only")
    by_length: dict[int, tuple[str, ...]] = {}
    for word in pool:
        by_length[len(word)] = (*by_length.get(len(word), ()), word)
    rng = random.Random(positions_key(seed, lang))
    words: list[str] = []
    done = 0
    for rung in sorted(LENGTHS):
        words += _fill(rng, rung - done, by_length)
        done = rung
        if rung == length:
            break
    return tuple(words)


def draw_target(length: int, lang: Lang, seed: int) -> str:
    """The target's letters: `draw_target_words` joined; `NoPositionsDraw` if there are none."""
    return "".join(draw_target_words(length, lang, seed))


def mint_positions(kind: str, length: int, lang: Lang, seed: int) -> Instance:
    """The kind's instance at the rung `length` for `seed`, proven by its witness."""
    if kind not in KINDS:
        raise ValueError(f"the positions suite's kinds are {KINDS}, not {kind!r}")
    if length not in LENGTHS:
        raise ValueError(f"a positions rung is one of {LENGTHS} letters, not {length}")
    names, _ = placeholder_schemas(kind, lang, "positions")
    params = {"target": draw_target(length, lang, seed), "unit": UNIT}
    if set(names) != set(params):
        raise ValueError(f"{kind}: drawn {sorted(params)}, its template states {names}")
    instance = Instance(
        procedure_id=kind, lang=lang, params=params, seed=seed, origin="minted", suite="positions"
    )
    prove(instance)
    return instance


def target_length(instance: Instance) -> int:
    """A positions instance's rung: its target's letters."""
    return len(str(instance.params["target"]))


def witness_words(instance: Instance) -> list[str]:
    """One lexicon word per target letter, with that letter in the kind's position, each chosen
    by a generator seeded from the instance, in target order."""
    if instance.seed is None:
        raise PositionsMismatch("no seed to build a witness from")
    kind = instance.procedure_id
    rng = random.Random(witness_key(instance.seed, kind, instance.lang))
    by_letter = positional_words(kind, instance.lang)
    words: list[str] = []
    for letter in str(instance.params["target"]):
        if letter not in by_letter:
            raise PositionsMismatch(f"{kind}: no lexicon word for {letter!r}")
        words.append(rng.choice(by_letter[letter]))
    return words


def witness(instance: Instance) -> str:
    """The construction: `witness_words`, single-spaced."""
    return " ".join(witness_words(instance))


def prove(instance: Instance) -> str:
    """`witness(instance)`, checked by the checker; `PositionsMismatch` if not satisfied."""
    text = witness(instance)
    report = check(instance.procedure_id, text, lang=instance.lang, **instance.params)
    if not report.satisfied:
        raise PositionsMismatch(
            f"{instance.procedure_id} {instance.params} (seed {instance.seed}): the witness "
            f"scores {report.score:.3f}: {report.violations[:3]}"
        )
    return text


def misplaced(instance: Instance) -> str:
    """The witness with its first word swapped for the first lexicon word whose letter in the
    kind's position is another eligible letter: the word count unchanged, one letter wrong."""
    words = witness_words(instance)
    kind, first = instance.procedure_id, str(instance.params["target"])[0]
    other = next(c for c in eligible_letters(kind, instance.lang) if c != first)
    words[0] = positional_words(kind, instance.lang)[other][0]
    return " ".join(words)
