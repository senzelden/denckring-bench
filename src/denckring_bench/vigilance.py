"""The vigilance suite: the pool's whole-alphabet letter rows at length (spec D11 §3).

Six pool rows, each graded by its own checker: `univocalic`, `bivocalic`, `letter_bank`,
`prisoners_constraint` and `tautogram` at a floor of `VIGILANCE_WORDS` = 150 words, and
`serial_lipogram` without one (its 26 parts fix the length). A run mints `n` instances per row
from the instance seeds, rows in `ROWS` order.

**Prompts.** The constraints templates (`data/prompts.<lang>.toml`) and the levels' floor line,
"Write at least 150 words (numerals do not count).", exactly as a floored pool row renders at
medium or hard; `serial_lipogram` renders as at easy. So a vigilance prompt is a pool prompt
that already ran live, at another floor (ruling R105). The rows' text, the floor and the
drawing constants are versioned together by `VIGILANCE_TEMPLATE_VERSION`.

**Draws.** Every draw leaves at least `MIN_WORDS` = 100 everyday words (ruling R110). A row
keeps its own easy sampler (`mint.mint` at the instance seed, so its params are the constraints
suite's for that seed), except where that rule narrows it (rulings R106, R110): `univocalic`
draws its vowel from `UNIVOCALIC_VOWELS` (a, e, i, o; u leaves fewer than `MIN_WORDS` everyday
words), `letter_bank` draws a bank of 8 to 10 letters from `BANK_LETTERS`, the ten commonest
English letters (another language's vowels and letters: `univocalic_vowels_for`,
`bank_letters_for`), redrawn while it leaves fewer than `MIN_WORDS` lexicon words or one of its
letters is in none of them (`NoVigilanceDraw` after `MAX_ATTEMPTS`), and `tautogram` draws its
initial from `tautogram_initials`, the letters that start at least `MIN_WORDS` lexicon words.
They draw from the suite's own generator (`vigilance_key`).

**Proof (D4).** The row's construction in `witnesses` at the instance's floor (a letter bank's
from its everyday words alone, `bank_witness`), checked by the row's checker and the floor at
minting; a failure raises `VigilanceMismatch`, never a redraw.

**Letter metrics.** The rows whose violations are forbidden letters of one fixed set over the
whole text (`LETTER_ROWS`: univocalic, bivocalic, letter_bank, prisoners_constraint) report
D11's shared metrics; `forbidden_letters` names each set, and `letter_report` counts an answer's
hits and letters with the lipogram suite's checker on that set, so they count as D10's do
(ruling R107).
"""

import hashlib
import json
import random
from itertools import cycle, islice
from typing import Any

from denckring import Lang, Report, check, get, get_pack

from denckring_bench.levels import count_words
from denckring_bench.lipograms import PROCEDURE_ID as LIPOGRAM_ID
from denckring_bench.lipograms import word_source as lexicon_word_source
from denckring_bench.mint import WORD_BAND, Instance, lexicon, mint, placeholder_schemas
from denckring_bench.templates import NoPromptTemplate
from denckring_bench.tiers import Exclusion, Row
from denckring_bench.witnesses import witness as row_witness

#: The suite's rows, in plan order.
ROWS: tuple[str, ...] = (
    "univocalic",
    "bivocalic",
    "letter_bank",
    "prisoners_constraint",
    "tautogram",
    "serial_lipogram",
)

#: The floor every floored row's prompt states and its witness meets.
VIGILANCE_WORDS = 150

#: Rows without the floor: `serial_lipogram`'s 26 parts fix its length.
UNFLOORED: frozenset[str] = frozenset({"serial_lipogram"})

#: The vowels a univocalic instance may draw (spec D11 §3: u leaves too few words).
UNIVOCALIC_VOWELS: tuple[str, ...] = ("a", "e", "i", "o")

#: The letters a bank is drawn from: the ten commonest in English (Lewand's table, a test holds
#: it), D10's nine and d.
BANK_LETTERS = "etaoinshrd"

#: Each language's univocalic vowels (R191): those of a, e, i, o, u that leave at least
#: `MIN_WORDS` everyday words with no other vowel, computed and frozen (a test holds the rule).
UNIVOCALIC_VOWELS_BY_LANG: dict[Lang, tuple[str, ...]] = {
    "en": UNIVOCALIC_VOWELS,
    "de": ("a", "e", "i", "o", "u"),
}

#: Each language's bank letters (R191): the ten commonest in its letter table, German's in
#: Beutelspacher's order (as `lipograms.LETTERS_BY_LANG`).
BANK_LETTERS_BY_LANG: dict[Lang, str] = {"en": BANK_LETTERS, "de": "enisratdhu"}

#: A bank's size, both ends included.
BANK_SIZES: tuple[int, int] = (8, 10)

#: Every draw must leave at least this many everyday lexicon words to write with (R110).
MIN_WORDS = 100

#: The rows whose draw the suite narrows to settings that leave `MIN_WORDS` words; every other
#: row's pool draw already does (a test holds it).
NARROWED: tuple[str, ...] = ("univocalic", "letter_bank", "tautogram")

#: Bank draws below `MIN_WORDS` before minting gives up.
MAX_ATTEMPTS = 100

#: Each row whose failures are forbidden letters, and the checker's rule for one (ruling R107).
LETTER_ROWS: dict[str, str] = {
    "univocalic": "foreign_vowel",
    "bivocalic": "foreign_vowel",
    "letter_bank": "letter_outside_bank",
    "prisoners_constraint": "tall_or_deep_letter",
}


class NoVigilanceDraw(RuntimeError):
    """`MAX_ATTEMPTS` bank draws all left fewer than `MIN_WORDS` everyday words."""


class VigilanceMismatch(Exception):
    """A minted instance's witness failed its checker or the floor (spec D11 §3)."""


def univocalic_vowels_for(lang: Lang) -> tuple[str, ...]:
    """The vowels a univocalic instance in `lang` may draw; `ValueError` for a language
    without them."""
    if (vowels := UNIVOCALIC_VOWELS_BY_LANG.get(lang)) is None:
        raise ValueError(f"no univocalic vowels for {lang!r}")
    return vowels


def bank_letters_for(lang: Lang) -> str:
    """The letters a bank in `lang` is drawn from; `ValueError` for a language without them."""
    if (letters := BANK_LETTERS_BY_LANG.get(lang)) is None:
        raise ValueError(f"no bank letters for {lang!r}")
    return letters


def constants(lang: Lang = "en") -> dict[str, Any]:
    """What a draw and its witness in `lang` depend on beyond the code, for the version pin
    (`VIGILANCE_TEMPLATE_VERSION`) and the manifest, that language's lexicon's content
    included. English's are what they were before German (R188)."""
    words = json.dumps(list(lexicon(lang))).encode()
    return {
        "lexicon_sha256": {lang: hashlib.sha256(words).hexdigest()},
        "rows": list(ROWS),
        "vigilance_words": VIGILANCE_WORDS,
        "unfloored": sorted(UNFLOORED),
        "univocalic_vowels": list(univocalic_vowels_for(lang)),
        "bank_letters": bank_letters_for(lang),
        "bank_sizes": list(BANK_SIZES),
        "min_words": MIN_WORDS,
        "narrowed": list(NARROWED),
        "tautogram_initials": "letters starting at least min_words lexicon words",
        "max_attempts": MAX_ATTEMPTS,
        "letter_rows": LETTER_ROWS,
        "word_band": WORD_BAND,
    }


def word_source(lang: Lang) -> str:
    """Where a vigilance run's words come from, for its manifest: the whole everyday lexicon
    (`mint.lexicon`), which the narrowed draws and the witnesses read."""
    return lexicon_word_source(lang)


def vigilance_rows(lang: Lang) -> tuple[list[Row], list[Exclusion]]:
    """The suite's rows in `lang`, in `ROWS` order, and the ones it cannot run, with why. Each
    row's existence proof is its witness, built per instance, so it is never external."""
    rows: list[Row] = []
    excluded: list[Exclusion] = []
    pack = get_pack(lang)
    for pid in ROWS:
        meta = get(pid).meta
        reason: str | None = None
        if lang not in meta.languages:
            reason = f"language: not offered in {lang}"
        elif missing := sorted(set(meta.requires) - pack.capabilities):
            reason = f"missing_capability: pack lacks {', '.join(missing)}"
        else:
            try:
                placeholder_schemas(pid, lang, "vigilance")
            except NoPromptTemplate:
                reason = f"no_prompt_hint: no {lang} template"
        if reason is not None:
            excluded.append(Exclusion(procedure_id=pid, reason=reason))
        else:
            rows.append(Row(procedure_id=pid, family=str(meta.family), external_proof=False))
    return rows, excluded


def vigilance_key(seed: int, procedure_id: str, lang: Lang) -> str:
    """The string a narrowed draw's generator is seeded with: no procedure id is `vigilance`,
    so it never equals a row's key (`mint.rng_key`)."""
    return f"{seed}:vigilance:{procedure_id}:{lang}"


def univocalic_words(vowel: str, lang: Lang) -> tuple[str, ...]:
    """The everyday lexicon's words whose only vowel is `vowel`."""
    vowels = get_pack(lang).vowels()
    return tuple(w for w in lexicon(lang) if set(w) & vowels == {vowel})


def bank_words(bank: str, lang: Lang) -> tuple[str, ...]:
    """The everyday lexicon's words spelled with the letters of `bank` alone."""
    letters = set(bank)
    return tuple(w for w in lexicon(lang) if set(w) <= letters)


def usable_bank(bank: str, lang: Lang) -> bool:
    """Whether `bank` leaves at least `MIN_WORDS` lexicon words and each of its letters is in
    one of them, so every letter can be used in an everyday word."""
    words = bank_words(bank, lang)
    return len(words) >= MIN_WORDS and set(bank) <= {c for w in words for c in w}


def draw_bank(rng: random.Random, lang: Lang) -> str:
    """A bank's size from `BANK_SIZES`, then that many distinct letters of `bank_letters_for`,
    sorted; the letters redrawn at that size while `usable_bank` refuses them, and
    `NoVigilanceDraw` after `MAX_ATTEMPTS` such draws."""
    size = rng.randint(*BANK_SIZES)
    pool = bank_letters_for(lang)
    for _ in range(MAX_ATTEMPTS):
        bank = "".join(sorted(rng.sample(pool, size)))
        if usable_bank(bank, lang):
            return bank
    raise NoVigilanceDraw(
        f"{MAX_ATTEMPTS} banks of {size} letters of {pool!r} each left fewer than "
        f"{MIN_WORDS} {lang} words"
    )


def tautogram_initials(lang: Lang) -> tuple[str, ...]:
    """The letters that start at least `MIN_WORDS` everyday lexicon words, in alphabet order."""
    words = lexicon(lang)
    return tuple(
        c for c in get_pack(lang).alphabet() if sum(w.startswith(c) for w in words) >= MIN_WORDS
    )


def draw_params(procedure_id: str, lang: Lang, seed: int) -> dict[str, Any]:
    """The row's parameters for `seed`: the narrowed draw for a `NARROWED` row, the row's own
    easy draw (`mint.mint`) for every other row."""
    rng = random.Random(vigilance_key(seed, procedure_id, lang))
    if procedure_id == "univocalic":
        return {"vowel": rng.choice(univocalic_vowels_for(lang))}
    if procedure_id == "letter_bank":
        return {"bank": draw_bank(rng, lang)}
    if procedure_id == "tautogram":
        if not (initials := tautogram_initials(lang)):
            raise NoVigilanceDraw(f"no letter starts {MIN_WORDS} {lang} words")
        return {"initial": rng.choice(initials)}
    return mint(procedure_id, lang, seed).params


def floor_words(procedure_id: str) -> int | None:
    """The floor an instance of the row states and is graded against."""
    return None if procedure_id in UNFLOORED else VIGILANCE_WORDS


def mint_vigilance(procedure_id: str, lang: Lang, seed: int) -> Instance:
    """The row's vigilance instance for `seed`, proven by its witness."""
    if procedure_id not in ROWS:
        raise ValueError(f"the vigilance suite's rows are {ROWS}, not {procedure_id!r}")
    names, _ = placeholder_schemas(procedure_id, lang, "vigilance")
    params = draw_params(procedure_id, lang, seed)
    if set(names) != set(params):
        raise ValueError(f"{procedure_id}: drawn {sorted(params)}, its template states {names}")
    instance = Instance(
        procedure_id=procedure_id,
        lang=lang,
        params=params,
        seed=seed,
        origin="minted",
        suite="vigilance",
        words=floor_words(procedure_id),
    )
    prove(instance)
    return instance


def bank_witness(instance: Instance) -> str:
    """A letter bank's construction from its everyday words alone: for each bank letter in
    turn, the first word holding it not yet covered, then the rest of the bank's words, cycled
    to the floor as one sentence. `usable_bank` guarantees every letter is in some word."""
    bank = str(instance.params["bank"])
    words = list(bank_words(bank, instance.lang))
    cover: list[str] = []
    for letter in bank:
        if not any(letter in w for w in cover):
            cover += [w for w in words if letter in w][:1]
    ordered = cover + [w for w in words if w not in cover]
    if not ordered or instance.words is None:
        raise VigilanceMismatch(f"letter_bank {bank}: no words or no floor to build to")
    return " ".join(islice(cycle(ordered), instance.words)) + "."


def witness(instance: Instance) -> str:
    """The row's construction (`witnesses.witness`) at the instance's floor; a letter bank's
    from words alone (`bank_witness`)."""
    if instance.procedure_id == "letter_bank":
        return bank_witness(instance)
    text = row_witness(instance)
    if text is None:
        raise VigilanceMismatch(f"{instance.procedure_id}: no witness for {instance.params}")
    return text


def prove(instance: Instance) -> str:
    """`witness(instance)`, checked by the row's checker and the floor; `VigilanceMismatch` if
    not."""
    text = witness(instance)
    report = check(instance.procedure_id, text, lang=instance.lang, **instance.params)
    words = count_words(text, instance.lang)
    if not report.satisfied or (instance.words is not None and words < instance.words):
        raise VigilanceMismatch(
            f"{instance.procedure_id} {instance.params} (seed {instance.seed}): the witness "
            f"scores {report.score:.3f} with {words} words: {report.violations[:3]}"
        )
    return text


def forbidden_letters(instance: Instance) -> str | None:
    """The letters a letter row's answer may not hold, sorted; `None` for any other row."""
    pack = get_pack(instance.lang)
    alphabet, vowels = pack.alphabet(), pack.vowels()
    if instance.procedure_id not in LETTER_ROWS:
        return None
    if instance.procedure_id == "univocalic":
        allowed = {str(instance.params["vowel"])}
        banned = [c for c in alphabet if c in vowels and c not in allowed]
    elif instance.procedure_id == "bivocalic":
        allowed = set(str(instance.params["vowels"]))
        banned = [c for c in alphabet if c in vowels and c not in allowed]
    elif instance.procedure_id == "letter_bank":
        banned = [c for c in alphabet if c not in str(instance.params["bank"])]
    else:
        banned = [c for c in alphabet if pack.exceeds_x_height(c)]
    return "".join(banned)


def letter_report(instance: Instance, text: str) -> Report:
    """`text` checked for the row's forbidden letters by the lipogram suite's checker: its
    `forbidden_letter` hits and `letters` metric, counted as D10 counts them (ruling R107).
    It folds an accented letter to its base letter; `prisoners_constraint`'s own checker counts
    one as tall (the accent rises above the x-height), so on accented text the hits may be fewer
    than that row's own violations ("é" is no hit here, a violation there).
    """
    forbidden = forbidden_letters(instance)
    if forbidden is None:
        raise ValueError(f"{instance.procedure_id} is no letter row of the vigilance suite")
    return check(LIPOGRAM_ID, text, lang=instance.lang, forbidden=forbidden)


def stray(instance: Instance) -> str:
    """The instance's witness with one letter put before its first word, the first letter of
    the alphabet that makes the row's checker fail it: the word count unchanged."""
    first, rest = witness(instance).split(" ", 1)
    for letter in get_pack(instance.lang).alphabet():
        text = f"{letter}{first} {rest}"
        if not check(instance.procedure_id, text, lang=instance.lang, **instance.params).satisfied:
            return text
    raise VigilanceMismatch(f"{instance.procedure_id}: no one letter breaks the witness")
