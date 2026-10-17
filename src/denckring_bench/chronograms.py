"""The chronogram suite: a passage of at least W words whose Roman-numeral letters total
exactly Y (spec D11 §2).

A chronogram instance is the `chronogram` checker with `year` = Y, drawn uniformly from
`YEARS` (1000 to 3000), held to a floor of W words, W one of `RUNGS` (100, 150; the rung). The
checker sums i = 1, v = 5, x = 10, l = 50, c = 100, d = 500 and m = 1000 additively over every
letter of the text, case and accents folded, digits counting nothing.

The draw is the suite's own generator (`chronogram_key`), keyed by seed and language and not by
W: the i-th instance of each rung asks for the same Y, so the rungs are paired and length is the
only thing that varies between them (as the lipogram length ladder's, ruling R95).

**Proof (D4).** A construction (`witness`): the fewest valued lexicon words that sum to Y
exactly (a dynamic programme over the word values, `fewest_words`), the choice among equally
short sums and among words of one value seeded from the instance, set among numeral-free
lexicon words (`numeral_free_words`, shuffled by the same generator and repeated) to W words in
all. Minting checks it with the checker and the floor; a mismatch raises `ChronogramMismatch`,
never a redraw. A Y that no sum of at most W valued words reaches has no witness: it is
redrawn from the same generator, and after `MAX_ATTEMPTS` such draws minting raises
`NoChronogramDraw`. With the lexicon's 343 one-valued words every Y in range is reached, so the
rule is a guard, not a filter (ruling R101).
"""

import hashlib
import json
import random
from functools import cache
from itertools import cycle, islice
from typing import Any

from denckring import Lang, check, get, get_pack

from denckring_bench.levels import count_words
from denckring_bench.lipograms import word_source as lexicon_word_source
from denckring_bench.mint import WORD_BAND, Instance, lexicon, placeholder_schemas
from denckring_bench.templates import NoPromptTemplate
from denckring_bench.tiers import Exclusion, Row

#: The checker every chronogram instance is graded by.
PROCEDURE_ID = "chronogram"

#: The rungs: the floor W, in words, an instance asks for.
RUNGS: tuple[int, ...] = (100, 150)

#: The range Y is drawn from, both ends included.
YEARS: tuple[int, int] = (1000, 3000)

#: The value of each Roman-numeral letter as the checker sums it (additively, in lower case
#: after folding); a test holds it to the installed checker over the whole lexicon.
ROMAN: dict[str, int] = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}

#: Draws of a Y without a witness before minting gives up.
MAX_ATTEMPTS = 100

#: The checker's rule for a total that is not Y.
WRONG_TOTAL = "wrong_total"


class NoChronogramDraw(RuntimeError):
    """`MAX_ATTEMPTS` draws of Y each had no witness within the floor."""


class ChronogramMismatch(Exception):
    """A minted instance's witness failed its checker or the floor (spec D11 §2)."""


def value(word: str) -> int:
    """A lower-case ASCII word's Roman-numeral total, as the checker sums it."""
    return sum(ROMAN.get(letter, 0) for letter in word)


def numeral_free_words(lang: Lang) -> tuple[str, ...]:
    """The everyday lexicon's words without a Roman-numeral letter, sorted."""
    return tuple(w for w in lexicon(lang) if value(w) == 0)


@cache
def valued_words(lang: Lang) -> dict[int, tuple[str, ...]]:
    """The everyday lexicon's words with a numeral letter, by value, each value's sorted."""
    out: dict[int, list[str]] = {}
    for word in lexicon(lang):
        if (v := value(word)) > 0:
            out.setdefault(v, []).append(word)
    return {v: tuple(words) for v, words in sorted(out.items())}


@cache
def fewest_words(lang: Lang, top: int = YEARS[1]) -> tuple[int | None, ...]:
    """For each total 0..`top`, the fewest valued words (a word may repeat) that sum to it, or
    `None` where no sum does: the dynamic programme the witness reads."""
    values = tuple(valued_words(lang))
    best: list[int | None] = [0] + [None] * top
    for total in range(1, top + 1):
        counts = [c for v in values if v <= total and (c := best[total - v]) is not None]
        best[total] = min(counts) + 1 if counts else None
    return tuple(best)


def constants(lang: Lang = "en") -> dict[str, Any]:
    """What a draw and its witness in `lang` depend on beyond the code, for the version pin
    (`CHRONOGRAM_TEMPLATE_VERSION`) and the manifest, that language's lexicon's content
    included. English's are what they were before German (R188)."""
    words = json.dumps(list(lexicon(lang))).encode()
    return {
        "lexicon_sha256": {lang: hashlib.sha256(words).hexdigest()},
        "procedure_id": PROCEDURE_ID,
        "rungs": list(RUNGS),
        "years": list(YEARS),
        "roman": ROMAN,
        "max_attempts": MAX_ATTEMPTS,
        "word_band": WORD_BAND,
    }


def word_source(lang: Lang) -> str:
    """Where a chronogram run's words come from, for its manifest: the lipogram suite's, the
    whole everyday lexicon (`mint.lexicon`)."""
    return lexicon_word_source(lang)


def chronogram_rows(lang: Lang) -> tuple[list[Row], list[Exclusion]]:
    """The suite's one row in `lang`, or none and why. Its existence proof is the witness,
    built per instance, so it is never external."""
    meta = get(PROCEDURE_ID).meta
    reason: str | None = None
    if lang not in meta.languages:
        reason = f"language: not offered in {lang}"
    elif missing := sorted(set(meta.requires) - get_pack(lang).capabilities):
        reason = f"missing_capability: pack lacks {', '.join(missing)}"
    else:
        try:
            placeholder_schemas(PROCEDURE_ID, lang, "chronogram")
        except NoPromptTemplate:
            reason = f"no_prompt_hint: no {lang} chronogram template"
    if reason is not None:
        return [], [Exclusion(procedure_id=PROCEDURE_ID, reason=reason)]
    return [Row(procedure_id=PROCEDURE_ID, family=str(meta.family), external_proof=False)], []


def chronogram_key(seed: int, lang: Lang) -> str:
    """The string a chronogram draw's generator is seeded with: no procedure id is
    `chronograms`, so it never equals a row's key (`mint.rng_key`); W is not in it (paired
    rungs)."""
    return f"{seed}:chronograms:{lang}"


def reachable(year: int, words: int, lang: Lang) -> bool:
    """Whether some sum of at most `words` valued words is `year`: the witness fills the rest
    of the floor with numeral-free words, of which it may need none."""
    best = fewest_words(lang)
    count = best[year] if 0 <= year < len(best) else None
    return count is not None and count <= words


def draw_year(rng: random.Random, words: int, lang: Lang) -> int:
    """Y from `YEARS`, redrawn from `rng` while it has no witness within `words` words;
    `NoChronogramDraw` after `MAX_ATTEMPTS` such draws."""
    for _ in range(MAX_ATTEMPTS):
        year = rng.randint(*YEARS)
        if reachable(year, words, lang):
            return year
    raise NoChronogramDraw(
        f"{MAX_ATTEMPTS} draws of a year in {YEARS} had no witness in {words} {lang} words"
    )


def mint_chronogram(words: int, lang: Lang, seed: int) -> Instance:
    """The chronogram instance at the rung `words` for `seed`, proven by its witness."""
    if words not in RUNGS:
        raise ValueError(f"a chronogram rung is one of {RUNGS} words, not {words}")
    names, _ = placeholder_schemas(PROCEDURE_ID, lang, "chronogram")
    params = {"year": draw_year(random.Random(chronogram_key(seed, lang)), words, lang)}
    if set(names) != set(params):
        raise ValueError(f"{PROCEDURE_ID}: drawn {sorted(params)}, its template states {names}")
    instance = Instance(
        procedure_id=PROCEDURE_ID,
        lang=lang,
        params=params,
        seed=seed,
        origin="minted",
        suite="chronogram",
        words=words,
    )
    prove(instance)
    return instance


def valued_choice(instance: Instance) -> list[str]:
    """The witness's valued words: the fewest that sum to Y (`fewest_words`), each step's value
    chosen among those on a shortest sum, and its word among the words of that value, by a
    generator seeded from the instance; in the order chosen."""
    return _choose(instance, _witness_rng(instance))


def _witness_rng(instance: Instance) -> random.Random:
    if instance.seed is None:
        raise ChronogramMismatch("no seed to build a witness from")
    return random.Random(f"{chronogram_key(instance.seed, instance.lang)}:witness")


def _choose(instance: Instance, rng: random.Random) -> list[str]:
    year = int(instance.params["year"])
    best, by_value = fewest_words(instance.lang), valued_words(instance.lang)
    if instance.words is None or not reachable(year, instance.words, instance.lang):
        raise ChronogramMismatch(f"{year}: no sum of valued words within the floor")
    chosen: list[str] = []
    left = year
    while left:
        need = best[left]
        assert need is not None  # reachable, and every step stays on a shortest sum
        step = rng.choice([v for v in by_value if v <= left and best[left - v] == need - 1])
        chosen.append(rng.choice(by_value[step]))
        left -= step
    return chosen


def witness(instance: Instance) -> str:
    """The construction: `valued_choice`'s words set at seeded places among numeral-free words
    (shuffled by the same generator, after the choice, and repeated) to exactly the floor W,
    single-spaced."""
    rng = _witness_rng(instance)
    valued = _choose(instance, rng)
    free = list(numeral_free_words(instance.lang))
    if instance.words is None or not free:
        raise ChronogramMismatch("no rung or no numeral-free words to build a witness from")
    rng.shuffle(free)
    text = list(islice(cycle(free), instance.words - len(valued)))
    for word in valued:
        text.insert(rng.randint(0, len(text)), word)
    return " ".join(text)


def prove(instance: Instance) -> str:
    """`witness(instance)`, checked by the checker and the floor; `ChronogramMismatch` if not."""
    text = witness(instance)
    report = check(instance.procedure_id, text, lang=instance.lang, **instance.params)
    words = count_words(text, instance.lang)
    if not report.satisfied or instance.words is None or words < instance.words:
        raise ChronogramMismatch(
            f"{instance.params['year']} (seed {instance.seed}): the witness scores "
            f"{report.score:.3f} with {words} words: {report.violations[:3]}"
        )
    return text
