"""Benchmark instances, minted from a seed rather than stored (spec D2).

A task is `(procedure_id, params, lang, seed)`. The parameters that define it are the
placeholders of the row's prompt template in `lang` (the bench's own, `templates`): those are
the only ones the prompt can tell the model about, so every other parameter is left unset and
the row's default applies. Each placeholder is drawn, in sorted name order, by

1. a hand-written sampler registered for `(procedure_id, param)` in `SAMPLERS` (never for a
   parameter name alone: ruling R23);
2. else the row's JSON schema, where it is uniformly drawable: an `enum`, a `boolean`, or an
   `integer` with both `minimum` and `maximum`;
3. else `Unmintable`, which `mintable_pool` turns into an exclusion. Nothing defaults silently.

A row with a required parameter its hint does not state (a `source` text, a data blob) is
`Unmintable` too: without the value there is no task to check, and the prompt cannot carry it.
The transform suite (spec D9, `transforms`) is the one exception: its prompts carry a source
text beside the task, so there `source` is the channel parameter (`CHANNELS`), drawn by the
suite rather than stated by a placeholder.

Levels (`levels`): easy is the draw above, unchanged. At medium and hard a row's generator is
seeded with the level too (`"{seed}:{procedure_id}:{lang}:{level}"`), so levels draw
independently, and `LEVEL_SAMPLERS` may replace a `(procedure_id, param)` sampler with a harder
one; a key it lacks falls back to the easy sampler, then the schema. An open row's instance at
medium or hard also carries its word floor.

Words come from upstream's graded English lexicon (`LanguagePack.graded_words()`, SCOWL size
bands, vendored in the pinned `denckring-en-data`), so a draw is reproducible from the repo and
the lexicon it read; `word_source(lang)` names that lexicon by its digest
(`PackProvenance.digests["graded_words"]`, R184) and the filter, for a run manifest.
"""

import random
from collections.abc import Callable
from functools import cache
from itertools import combinations
from typing import Any, Literal

from denckring import Lang, MissingCapability, get, get_pack, pack_provenance
from pydantic import (
    BaseModel,
    ConfigDict,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from denckring_bench.levels import Level, level_unproven, level_unproven_reason, word_floor
from denckring_bench.templates import (
    Ladder,
    NoPromptTemplate,
    Suite,
    TurnPart,
    placeholders,
    suite_placeholders,
    template,
)
from denckring_bench.tiers import Exclusion, Row, met_cases, phase1_pool

#: The most common SCOWL band: everyday words, so a drawn target is a fair thing to ask for.
WORD_BAND = 10
WORD_LENGTHS = (4, 8)


class Instance(BaseModel):
    """One benchmark task.

    A minted instance (`origin="minted"`) carries only its row's placeholder parameters, drawn
    from `seed`; everything else is the row's default. A fixture instance
    (`origin="fixture"`, `seed=None`) carries its golden case's full params, so checking the
    case's text with them reproduces the case's recorded verdict; only cases whose unstated
    params are at their defaults become instances (ruling R28).
    """

    model_config = ConfigDict(frozen=True)

    procedure_id: str
    lang: Lang
    #: JSON-serialisable values only.
    params: dict[str, Any]
    seed: int | None
    origin: Literal["minted", "fixture"]
    #: The difficulty level it was minted at; results written before levels are easy.
    level: Level = "easy"
    #: The word floor the prompt states and the grade enforces (`levels`); `None` at easy and
    #: for a shaped row.
    word_floor: int | None = None
    #: `"transforms"` for a transform instance (spec D9: `params` carry its `source` text),
    #: `"lipograms"` for a lipogram instance (spec D10: `params` are its `forbidden` letters),
    #: `"chronogram"` for a chronogram instance (D11 §2: `params` are its `year`),
    #: `"vigilance"` for a vigilance instance (D11 §3: a pool row's own `params`),
    #: `"turns"` for a conversation or its control (D11 §5: `params` are its `forbidden` letters),
    #: `"positions"` for a word-positions instance (D11 §6: a telestich's or an acrostic's
    #: `target` with `unit="word"`);
    #: `None`, and omitted from the JSON, for a constraints instance, so its JSON is what it
    #: always was.
    suite: (
        Literal["transforms", "lipograms", "chronogram", "vigilance", "turns", "positions"] | None
    ) = None
    #: A length-ladder lipogram's rung (spec D11 §1): the floor W its window starts at, the
    #: ceiling being `lipograms.ceiling_of(W)`; a chronogram's rung (D11 §2), its floor W; a
    #: floored vigilance row's floor (D11 §3); a turns instance's floor (D11 §5: each turn's, or
    #: the control's). `None`, and omitted from the JSON, for every other instance, a
    #: size-ladder lipogram's included (its floor is the suite's).
    words: int | None = None
    #: A turns instance's number of turns (spec D11 §5): a conversation's (more than 1), its
    #: `forbidden` letters one per turn in the order they join; or 1, its single-turn control.
    #: `None`, and omitted from the JSON, for every other instance.
    turns: int | None = None
    #: The one turn of a conversation this instance stands for (`turns.turn_instance`): its
    #: `forbidden` letters are the first `turn` of the conversation's, the set that turn is
    #: graded with. Built to render and grade a turn, never stored in a record; `None`, and
    #: omitted from the JSON, otherwise.
    turn: int | None = None

    @model_validator(mode="after")
    def _floor_fits_level(self) -> "Instance":
        if self.word_floor is not None and (self.level == "easy" or self.word_floor < 1):
            raise ValueError(f"an easy instance has no floor, and a floor is positive: {self!r}")
        if self.origin == "fixture" and self.level != "easy":
            raise ValueError("a fixture instance is the golden case's task: easy only")
        if self.suite == "transforms" and (
            self.origin != "minted"
            or self.word_floor is not None
            or not isinstance(self.params.get("source"), str)
        ):
            raise ValueError("a transform instance is minted, has a source text and no floor")
        if self.suite == "lipograms" and (
            self.origin != "minted"
            or self.level != "easy"
            or self.word_floor is not None
            or set(self.params) != {"forbidden"}
            or not isinstance(self.params["forbidden"], str)
        ):
            # Its floor is the suite's own (`lipograms.LIPOGRAM_WORDS`), stated by its template.
            raise ValueError("a lipogram instance is minted at easy, forbids letters, no floor")
        if self.suite == "chronogram" and (
            self.origin != "minted"
            or self.level != "easy"
            or self.word_floor is not None
            or set(self.params) != {"year"}
            or not isinstance(self.params["year"], int)
            or isinstance(self.params["year"], bool)
            or self.words is None
        ):
            # Its floor is its rung (`words`), stated by its template.
            raise ValueError("a chronogram instance is minted at easy, has a year and a rung")
        if self.suite == "vigilance" and (
            self.origin != "minted" or self.level != "easy" or self.word_floor is not None
        ):
            # Its floor, if its row has one, is `words`, stated by the levels' floor line.
            raise ValueError("a vigilance instance is minted at easy, its floor in words")
        if self.suite == "positions":
            self._check_positions()
        if self.suite == "turns":
            self._check_turns()
        elif self.turns is not None or self.turn is not None:
            raise ValueError("only a turns instance has turns")
        rungs = ("lipograms", "chronogram", "vigilance", "turns")
        if self.words is not None and (self.suite not in rungs or self.words < 1):
            raise ValueError(
                "only a length-ladder lipogram, a chronogram, a vigilance row or a turns "
                "instance has a rung, a positive word count"
            )
        return self

    def _check_positions(self) -> None:
        """A positions instance (spec D11 §6) is a telestich or an acrostic minted at easy, by
        word, its target lower-case ASCII letters; it has no floor: the target fixes its words."""
        target = self.params.get("target")
        if (
            self.procedure_id not in ("telestich", "acrostic")
            or self.origin != "minted"
            or self.level != "easy"
            or self.word_floor is not None
            or set(self.params) != {"target", "unit"}
            or self.params["unit"] != "word"
            or not isinstance(target, str)
            or not target
            or not (target.isascii() and target.isalpha() and target.islower())
        ):
            raise ValueError("a positions instance is a word telestich or acrostic at easy")

    def _check_turns(self) -> None:
        """A turns instance (spec D11 §5) is minted at easy with a floor in `words`, forbids
        letters, one per turn: a conversation as many as its turns, one turn of it as many as
        its number, a control (one turn) any."""
        forbidden = self.params.get("forbidden")
        if (
            self.origin != "minted"
            or self.level != "easy"
            or self.word_floor is not None
            or set(self.params) != {"forbidden"}
            or not isinstance(forbidden, str)
            or not forbidden
            or self.words is None
            or self.turns is None
            or self.turns < 1
        ):
            raise ValueError("a turns instance is minted at easy, forbids letters, has turns")
        if self.turn is not None and not (self.turns > 1 and 1 <= self.turn <= self.turns):
            raise ValueError(f"turn {self.turn} is no turn of a {self.turns}-turn conversation")
        expected = self.turn if self.turn is not None else self.turns if self.turns > 1 else None
        if expected is not None and len(forbidden) != expected:
            raise ValueError(f"turn {expected} of a conversation forbids {expected} letters")

    @model_serializer(mode="wrap")
    def _omit_unset_suite(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for key in ("suite", "words", "turns", "turn"):
                if data.get(key, 0) is None:
                    data.pop(key)
        return data


class Unmintable(Exception):
    """No sampler and no drawable schema for a placeholder parameter."""

    def __init__(self, procedure_id: str, param: str, reason: str) -> None:
        self.procedure_id = procedure_id
        self.param = param
        self.reason = reason
        super().__init__(f"{procedure_id}: cannot mint {param!r}: {reason}")


class NoLexiconDigest(ValueError):
    """The installed pack publishes no `graded_words` digest (`PackProvenance.digests`): a
    minted run's word source cannot name its lexicon (R184), so it refuses before any call."""

    def __init__(self, lang: Lang) -> None:
        self.lang = lang
        super().__init__(
            f"the {lang!r} pack's provenance has no graded_words digest: a minted run's word "
            "source names its lexicon by that digest (R184); refusing before any model call"
        )


Sampler = Callable[[random.Random, Lang], Any]


# --- hand-written samplers ------------------------------------------------------------------


def _letter(rng: random.Random, lang: Lang) -> str:
    return rng.choice(get_pack(lang).alphabet())


@cache
def _vowels(lang: Lang) -> tuple[str, ...]:
    """The vowels a vowel draw picks from, sorted: the pack's vowels that are in its alphabet
    (R191). In English that is every vowel; in German it leaves out ä, ö and ü, which the
    checkers count as a, o and u."""
    pack = get_pack(lang)
    return tuple(sorted(set(pack.vowels()) & set(pack.alphabet())))


def _vowel(rng: random.Random, lang: Lang) -> str:
    return rng.choice(_vowels(lang))


def _consonants(lang: Lang) -> list[str]:
    vowels = _vowels(lang)
    return [c for c in get_pack(lang).alphabet() if c not in vowels]


def _consonant(rng: random.Random, lang: Lang) -> str:
    return rng.choice(_consonants(lang))


def _two_vowels(rng: random.Random, lang: Lang) -> str:
    return "".join(sorted(rng.sample(_vowels(lang), 2)))


def _some_consonants(rng: random.Random, lang: Lang) -> str:
    return "".join(sorted(rng.sample(_consonants(lang), rng.randint(2, 3))))


@cache
def words_between(lang: Lang, low: int, high: int) -> tuple[str, ...]:
    """The everyday lexicon's words of `low` to `high` letters, sorted (see `word_source`)."""
    table = get_pack(lang).graded_words()
    return tuple(
        sorted(
            w
            for w, band in table.items()
            if band <= WORD_BAND and w.isascii() and w.isalpha() and w.islower()
            if low <= len(w) <= high
        )
    )


def _word_of(low: int, high: int) -> Sampler:
    def draw(rng: random.Random, lang: Lang) -> str:
        return rng.choice(words_between(lang, low, high))

    return draw


_word = _word_of(*WORD_LENGTHS)


def _between(low: int, high: int) -> Sampler:
    def draw(rng: random.Random, lang: Lang) -> int:
        return rng.randint(low, high)

    return draw


#: The word lengths drawn from the lexicon at each level, across every word sampler (a test
#: holds every draw inside); easy's is `WORD_LENGTHS`, as before levels.
LEVEL_WORD_LENGTHS: dict[Level, tuple[int, int]] = {
    "easy": WORD_LENGTHS,
    "medium": (4, 10),
    "hard": (4, 12),
}


def lexicon_source(lang: Lang) -> str:
    """The everyday lexicon `lang`'s words come from, by its digest (`PackProvenance.digests`,
    R184): shared by every word source the bench records, so they cannot drift apart.
    `NoLexiconDigest` if the pack publishes none."""
    digest = pack_provenance(lang).digests.get("graded_words")
    if digest is None:
        raise NoLexiconDigest(lang)
    return f"graded_words:sha256={digest}"


def word_source(lang: Lang, level: Level = "easy") -> str:
    """Where drawn words come from, for a run manifest: the everyday lexicon by its digest
    (`PackProvenance.digests`, R184) and the filter (the lengths drawn at `level`)."""
    low, high = LEVEL_WORD_LENGTHS[level]
    source = f"{lexicon_source(lang)}:band<={WORD_BAND}:len{low}-{high}:ascii-lower"
    # A medium or hard liponym's word is not drawn from the lexicon.
    return source + LIPONYM_SOURCES.get(lang, {}).get(level, "")


#: The suffix naming where a medium or hard liponym's word comes from, per language.
LIPONYM_SOURCES: dict[Lang, dict[Level, str]] = {
    "en": {"medium": "+liponym:bench-common-words", "hard": "+liponym:brown-top10"},
    "de": {"medium": "+liponym:bench-common-words-de", "hard": "+liponym:leipzig-top10"},
}


#: Integer ranges, inclusive: benchmark choices (rulings in the T2 report). The test holds each
#: inside the row's schema bounds and around the row's default where it has one.
INT_RANGES: dict[tuple[str, str], tuple[int, int]] = {
    ("alliterative_verse", "minimum"): (2, 4),
    ("tmesis", "minimum"): (1, 3),
    ("paragram", "minimum"): (1, 3),
    ("charade", "parts"): (2, 3),
    ("sentence_length_constraint", "words"): (3, 12),
    ("snowball", "start"): (1, 3),
    ("snowball", "step"): (1, 2),
    ("reverse_snowball", "start"): (6, 10),
    ("reverse_snowball", "step"): (-2, -1),
    ("snowball_sentence", "start"): (1, 3),
    ("snowball_sentence", "step"): (1, 2),
    ("chronogram", "year"): (1000, 2026),
    ("pangrammatic_window", "max_length"): (40, 100),
}

#: Every hand sampler, registered per `(procedure_id, param)` and never by name alone (ruling
#: R23): the same name means a letter on one row and a word on another (`forbidden`), so a
#: name-keyed match would hand a future row a wrong-typed draw without anything noticing.
SAMPLERS: dict[tuple[str, str], Sampler] = {
    ("lipogram", "forbidden"): _letter,
    ("pangrammatic_lipogram", "forbidden"): _letter,
    ("tautogram", "initial"): _letter,
    ("homoteleuton", "final"): _letter,
    ("abecedarian", "start"): _letter,
    ("serial_lipogram", "start"): _letter,
    ("univocalic", "vowel"): _vowel,
    ("bivocalic", "vowels"): _two_vowels,
    ("monoconsonantal", "consonant"): _consonant,
    ("consonantal_lipogram", "forbidden"): _some_consonants,
    ("acrostic", "target"): _word,
    ("telestich", "target"): _word,
    ("beau_present", "name"): _word,
    ("belle_absente", "name"): _word,
    ("letter_bank", "bank"): _word,
    ("anaphora", "opening"): _word,
    ("epistrophe", "closing"): _word,
    ("liponym", "forbidden"): _word,
    # Initials and finals are one line each, so both words need the same length.
    ("double_acrostic", "first"): _word_of(5, 5),
    ("double_acrostic", "last"): _word_of(5, 5),
    **{key: _between(low, high) for key, (low, high) in INT_RANGES.items()},
}


# --- harder draws (levels) ------------------------------------------------------------------
#
# Letter difficulty is measured on the same lexicon words are drawn from (the pack's public
# `graded_words()`, band <= WORD_BAND, ASCII lower-case: 3973 words at denckring-en-data 0.3.1),
# so it is reproducible from the lock file and needs no outside table: a letter is "frequent" in
# proportion to how many of those words contain it, which is the share of everyday vocabulary
# forbidding it rules out. Rare initials and finals are counted the same way. Word frequency is
# the one thing the lexicon cannot give, so `liponym` uses the published table below.

#: How many letters count as the most frequent (hard lipograms) or the rarest usable (hard
#: tautograms and homoteleuta).
TOP_LETTERS = 8

#: A harder setting must leave at least this many lexicon words to write with: fewer, and a text
#: of hundreds of words is repetition, not writing.
MIN_USABLE_WORDS = 20

#: A letter is a usable initial or final only if at least `MIN_USABLE_WORDS` lexicon words start
#: or end with it.
MIN_POSITIONAL_WORDS = MIN_USABLE_WORDS

#: The words a letter bank's or beau présent's letters must form at each level (ruling R49): a
#: 300-word text from 20 words uses each about 15 times, so hard asks for twice as many. No
#: 4-5 letter word reaches 40, so hard draws 4-6 letters (29 words at denckring-en-data 0.3.1).
MIN_BANK_WORDS: dict[Level, int] = {"medium": MIN_USABLE_WORDS, "hard": 2 * MIN_USABLE_WORDS}

#: A consonant is usable for a monoconsonantal text only if at least this many lexicon words
#: have it as their only consonant (d, n, r, s, t at denckring-en-data 0.3.1).
MIN_MONOCONSONANTAL_WORDS = 7

#: The ten most frequent word forms of the Brown Corpus (Kucera and Francis, *Computational
#: Analysis of Present-Day American English*, 1967), most frequent first: the words a hard
#: liponym forbids, since a lexicon band says nothing about frequency.
FREQUENT_WORDS: tuple[str, ...] = ("the", "of", "and", "to", "a", "in", "that", "is", "was", "he")

#: The words a medium liponym forbids: the bench's own curated list of common English function
#: and content words beyond `FREQUENT_WORDS`, each of at least three letters and in the everyday
#: band (a test holds both). Curated rather than drawn, because the band's short words include
#: abbreviations and contraction remnants (`cs`, `re`, `hes`) that make the task free.
COMMON_WORDS: tuple[str, ...] = (
    "for", "with", "his", "but", "not", "you", "are", "they", "have", "this", "from", "had",
    "one", "all", "she", "there", "would", "their", "will", "when", "who", "him", "been", "has",
    "more", "were", "what", "can", "said", "out", "some", "into", "only", "other", "also",
    "then", "them", "her", "its", "about", "which", "could", "time", "these", "two", "may",
    "first", "any", "new", "like", "our", "over", "such", "man", "even", "most", "made",
    "after", "back", "many", "must", "way", "well", "before", "down", "good", "just", "those",
    "people", "how", "too", "little", "very", "still", "own", "see", "men", "work", "long",
    "here", "get", "both", "between", "life", "being", "under", "never", "day", "same",
    "another", "know", "while", "last", "might", "great", "old", "year", "off", "come", "since",
    "against", "came", "right", "three", "use", "states", "few", "house", "world", "without",
    "again", "place", "around", "however", "home", "small", "found", "thought", "went", "say",
    "part", "once", "high", "every", "school", "upon",
)  # fmt: skip

#: The ten most frequent German word forms (Projekt Deutscher Wortschatz, Universität Leipzig,
#: top word forms as of 2001-01-08, as reproduced at
#: de.wiktionary.org/wiki/Benutzer:Baisemain/10000), most frequent first: the words a hard German
#: liponym forbids.
FREQUENT_WORDS_DE: tuple[str, ...] = (
    "der", "die", "und", "in", "den", "von", "zu", "das", "mit", "sich",
)  # fmt: skip

#: The words a medium German liponym forbids, curated as `COMMON_WORDS` is: ranks 11 to 160 of
#: the same Leipzig list, lower-cased and de-duplicated, in rank order, each of at least three
#: letters and in the everyday band (a test holds both), with names, units and abbreviations
#: left out (prozent, mark, dm, uhr, deutschland), and the nouns mensch(en), million(en),
#: jahr(e, en), ende and zeit, the old spelling daß, and worden (outside the everyday band). A
#: word with an umlaut stays: the liponym checker is given the word itself, not the ASCII lexicon.
COMMON_WORDS_DE: tuple[str, ...] = (
    "des", "auf", "für", "ist", "dem", "nicht", "ein", "eine", "als", "auch", "werden", "aus",
    "hat", "sie", "nach", "wird", "bei", "einer", "sind", "noch", "wie", "einem", "über", "einen",
    "zum", "war", "haben", "nur", "oder", "aber", "vor", "zur", "bis", "mehr", "durch", "man",
    "sein", "wurde", "sei", "hatte", "kann", "gegen", "vom", "können", "schon", "wenn", "habe",
    "seine", "ihre", "dann", "unter", "wir", "soll", "ich", "eines", "zwei", "diese", "dieser",
    "wieder", "keine", "seiner", "will", "zwischen", "immer", "was", "sagte", "gibt", "alle",
    "diesem", "seit", "muss", "wurden", "beim", "doch", "jetzt", "waren", "drei", "neue", "neuen",
    "damit", "bereits", "ihr", "seinen", "müssen", "ihrer", "ohne", "sondern", "selbst", "ersten",
    "nun", "etwa", "heute", "ihren", "weil", "ihm", "seien", "anderen", "werde", "sagt", "rund",
    "ihn", "jedoch", "sollen", "ins", "seinem", "uns",
)  # fmt: skip

#: Each language's hard and medium liponym words; a language without an entry cannot mint one.
FREQUENT_WORDS_BY_LANG: dict[Lang, tuple[str, ...]] = {
    "en": FREQUENT_WORDS,
    "de": FREQUENT_WORDS_DE,
}
COMMON_WORDS_BY_LANG: dict[Lang, tuple[str, ...]] = {"en": COMMON_WORDS, "de": COMMON_WORDS_DE}


def frequent_words_for(lang: Lang) -> tuple[str, ...]:
    """The words a hard liponym in `lang` forbids; `Unmintable` for a language without them."""
    if (words := FREQUENT_WORDS_BY_LANG.get(lang)) is None:
        raise Unmintable("liponym", "forbidden", f"no frequent-word list in {lang!r}")
    return words


def common_words_for(lang: Lang) -> tuple[str, ...]:
    """The words a medium liponym in `lang` forbids; `Unmintable` for a language without them."""
    if (words := COMMON_WORDS_BY_LANG.get(lang)) is None:
        raise Unmintable("liponym", "forbidden", f"no common-word list in {lang!r}")
    return words


#: The lexicon's word lengths, inclusive: every length a word can have.
LEXICON_LENGTHS: tuple[int, int] = (1, 1_000)


def lexicon(lang: Lang) -> tuple[str, ...]:
    """Every word the samplers draw from, any length: band <= WORD_BAND, ASCII lower-case."""
    return words_between(lang, *LEXICON_LENGTHS)


@cache
def letter_counts(lang: Lang) -> dict[str, int]:
    """For each letter of the alphabet, how many lexicon words contain it."""
    words = lexicon(lang)
    return {c: sum(c in w for w in words) for c in get_pack(lang).alphabet()}


def _ranked(counts: dict[str, int]) -> list[str]:
    """Keys by count, most first; ties by key, so the order is stable."""
    return sorted(counts, key=lambda k: (-counts[k], k))


def frequent_letters(lang: Lang, consonants_only: bool = False) -> list[str]:
    """The `TOP_LETTERS` letters most lexicon words contain, most first."""
    counts = letter_counts(lang)
    if consonants_only:
        counts = {c: n for c, n in counts.items() if c not in _vowels(lang)}
    return _ranked(counts)[:TOP_LETTERS]


@cache
def positional_counts(lang: Lang, final: bool) -> dict[str, int]:
    """For each letter, how many lexicon words start (or with `final`, end) with it."""
    words = lexicon(lang)
    return {
        c: sum((w[-1] if final else w[0]) == c for w in words) for c in get_pack(lang).alphabet()
    }


def usable_positional(lang: Lang, final: bool) -> list[str]:
    """Letters at least `MIN_POSITIONAL_WORDS` lexicon words start (end) with, rarest first."""
    counts = positional_counts(lang, final)
    return _ranked({c: n for c, n in counts.items() if n >= MIN_POSITIONAL_WORDS})[::-1]


def _vowels_of(word: str, lang: Lang) -> frozenset[str]:
    return frozenset(word) & frozenset(_vowels(lang))


@cache
def vowel_set_counts(lang: Lang, size: int) -> dict[str, int]:
    """For each set of `size` vowels (as sorted letters), how many lexicon words use some vowel
    and no vowel outside it."""
    vowels = _vowels(lang)
    words = [(w, _vowels_of(w, lang)) for w in lexicon(lang)]
    return {
        "".join(group): sum(1 for _, used in words if used and used <= set(group))
        for group in combinations(vowels, size)
    }


def rarest_vowel_sets(lang: Lang, size: int, keep: int) -> list[str]:
    """The `keep` vowel sets of `size` fewest lexicon words can be written with, rarest first."""
    return _ranked(vowel_set_counts(lang, size))[::-1][:keep]


@cache
def monoconsonantal_counts(lang: Lang) -> dict[str, int]:
    """For each consonant, how many lexicon words have it as their only consonant."""
    words = lexicon(lang)
    vowels = set(_vowels(lang))
    return {c: sum(set(w) - vowels == {c} for w in words) for c in _consonants(lang)}


def usable_monoconsonants(lang: Lang) -> list[str]:
    counts = monoconsonantal_counts(lang)
    return sorted(c for c, n in counts.items() if n >= MIN_MONOCONSONANTAL_WORDS)


def _weighted_sample(rng: random.Random, weights: dict[str, int], k: int) -> list[str]:
    """`k` distinct keys, each pick weighted by its count among those left."""
    left = dict(sorted(weights.items()))
    picked: list[str] = []
    for _ in range(k):
        choice = rng.choices(list(left), weights=list(left.values()))[0]
        picked.append(choice)
        del left[choice]
    return picked


def _frequent_letter(top: bool) -> Sampler:
    """A letter weighted by how many lexicon words contain it; with `top`, only the
    `TOP_LETTERS` most frequent."""

    def draw(rng: random.Random, lang: Lang) -> str:
        counts = letter_counts(lang)
        if top:
            counts = {c: counts[c] for c in frequent_letters(lang)}
        return _weighted_sample(rng, counts, 1)[0]

    return draw


def _frequent_consonants(k: int, top: bool) -> Sampler:
    def draw(rng: random.Random, lang: Lang) -> str:
        counts = {c: letter_counts(lang)[c] for c in _consonants(lang)}
        if top:
            counts = {c: counts[c] for c in frequent_letters(lang, consonants_only=True)}
        return "".join(sorted(_weighted_sample(rng, counts, k)))

    return draw


def _positional_letter(final: bool, rarest: bool) -> Sampler:
    def draw(rng: random.Random, lang: Lang) -> str:
        usable = usable_positional(lang, final)
        return rng.choice(sorted(usable[:TOP_LETTERS] if rarest else usable))

    return draw


def _vowel_set(size: int, keep: int) -> Sampler:
    def draw(rng: random.Random, lang: Lang) -> str:
        return rng.choice(sorted(rarest_vowel_sets(lang, size, keep)))

    return draw


def _monoconsonant(rng: random.Random, lang: Lang) -> str:
    return rng.choice(usable_monoconsonants(lang))


def _one_of(*values: Any) -> Sampler:
    def draw(rng: random.Random, lang: Lang) -> Any:
        return rng.choice(values)

    return draw


def _frequent_word(rng: random.Random, lang: Lang) -> str:
    return rng.choice(frequent_words_for(lang))


def _common_word(rng: random.Random, lang: Lang) -> str:
    return rng.choice(common_words_for(lang))


@cache
def formable_counts(lang: Lang, low: int, high: int) -> dict[str, int]:
    """For each lexicon word of `low` to `high` letters, how many lexicon words use only its
    letters (itself included): what a letter bank or a beau présent leaves to write with."""
    sets = [frozenset(w) for w in lexicon(lang)]
    return {w: sum(s <= frozenset(w) for s in sets) for w in words_between(lang, low, high)}


def _formable_word(low: int, high: int, least: int) -> Sampler:
    """A word of `low` to `high` letters whose letters form at least `least` everyday words."""

    def draw(rng: random.Random, lang: Lang) -> str:
        counts = formable_counts(lang, low, high)
        return rng.choice(sorted(w for w, n in counts.items() if n >= least))

    return draw


def _word_without_q(low: int, high: int) -> Sampler:
    """A word of `low` to `high` letters with no q: no everyday word ends in q, so a q in a
    target of final letters is met only by the bare letter or a proper name."""

    def draw(rng: random.Random, lang: Lang) -> str:
        return rng.choice([w for w in words_between(lang, low, high) if "q" not in w])

    return draw


#: Integer ranges at medium and hard, inclusive, within schema bounds (a test holds them there).
LEVEL_INT_RANGES: dict[Level, dict[tuple[str, str], tuple[int, int]]] = {
    "medium": {
        ("alliterative_verse", "minimum"): (3, 5),
        ("tmesis", "minimum"): (2, 4),
        ("paragram", "minimum"): (2, 4),
        ("charade", "parts"): (2, 3),
        ("sentence_length_constraint", "words"): (8, 16),
        ("reverse_snowball", "start"): (9, 12),
        ("snowball_sentence", "start"): (2, 4),
        ("chronogram", "year"): (2000, 3999),
        ("pangrammatic_window", "max_length"): (30, 60),
    },
    "hard": {
        ("alliterative_verse", "minimum"): (5, 7),
        ("tmesis", "minimum"): (4, 6),
        ("paragram", "minimum"): (4, 6),
        ("charade", "parts"): (3, 3),
        ("sentence_length_constraint", "words"): (15, 25),
        ("reverse_snowball", "start"): (12, 15),
        ("snowball_sentence", "start"): (3, 6),
        ("snowball_sentence", "step"): (2, 3),
        ("chronogram", "year"): (4000, 7999),
        # 29: "Sphinx of black quartz, judge my vow" fits; below it only perfect pangrams, which
        # are abbreviation salad, not the "ordinary prose" the prompt asks for.
        ("pangrammatic_window", "max_length"): (29, 40),
    },
}

#: The harder samplers, per level and `(procedure_id, param)` (never by name alone, R23). A key
#: absent here draws as at easy, from its own level-seeded generator.
LEVEL_SAMPLERS: dict[Level, dict[tuple[str, str], Sampler]] = {
    "medium": {
        ("lipogram", "forbidden"): _frequent_letter(top=False),
        ("pangrammatic_lipogram", "forbidden"): _frequent_letter(top=False),
        ("consonantal_lipogram", "forbidden"): _frequent_consonants(3, top=False),
        ("tautogram", "initial"): _positional_letter(final=False, rarest=False),
        ("homoteleuton", "final"): _positional_letter(final=True, rarest=False),
        ("monoconsonantal", "consonant"): _monoconsonant,
        ("bivocalic", "vowels"): _vowel_set(2, keep=6),
        ("liponym", "forbidden"): _common_word,
        ("acrostic", "target"): _word_of(7, 10),
        ("telestich", "target"): _word_without_q(7, 10),
        ("double_acrostic", "first"): _word_of(6, 6),
        ("double_acrostic", "last"): _word_without_q(6, 6),
        ("belle_absente", "name"): _word_of(6, 9),
        ("beau_present", "name"): _formable_word(4, 6, MIN_BANK_WORDS["medium"]),
        ("letter_bank", "bank"): _formable_word(4, 6, MIN_BANK_WORDS["medium"]),
        # Ruling R48: one line per letter; a word per letter needs an x word every 26.
        ("abecedarian", "unit"): _one_of("line"),
        **{key: _between(low, high) for key, (low, high) in LEVEL_INT_RANGES["medium"].items()},
    },
    "hard": {
        ("lipogram", "forbidden"): _frequent_letter(top=True),
        ("pangrammatic_lipogram", "forbidden"): _frequent_letter(top=True),
        ("consonantal_lipogram", "forbidden"): _frequent_consonants(4, top=True),
        ("tautogram", "initial"): _positional_letter(final=False, rarest=True),
        ("homoteleuton", "final"): _positional_letter(final=True, rarest=True),
        ("monoconsonantal", "consonant"): _monoconsonant,
        ("univocalic", "vowel"): _vowel_set(1, keep=3),
        ("bivocalic", "vowels"): _vowel_set(2, keep=3),
        ("liponym", "forbidden"): _frequent_word,
        ("acrostic", "target"): _word_of(9, 12),
        ("telestich", "target"): _word_without_q(9, 12),
        ("double_acrostic", "first"): _word_of(7, 7),
        ("double_acrostic", "last"): _word_without_q(7, 7),
        ("belle_absente", "name"): _word_of(9, 12),
        ("beau_present", "name"): _formable_word(4, 6, MIN_BANK_WORDS["hard"]),
        ("letter_bank", "bank"): _formable_word(4, 6, MIN_BANK_WORDS["hard"]),
        ("anaphora", "unit"): _one_of("clause"),
        ("epistrophe", "unit"): _one_of("clause"),
        ("abecedarian", "unit"): _one_of("line"),
        ("palindrome", "unit"): _one_of("letter"),
        **{key: _between(low, high) for key, (low, high) in LEVEL_INT_RANGES["hard"].items()},
    },
}


def sampler_for(procedure_id: str, param: str, level: Level = "easy") -> Sampler | None:
    """The hand sampler for a placeholder at `level`: the level's own, else easy's."""
    key = (procedure_id, param)
    if level != "easy" and (harder := LEVEL_SAMPLERS[level].get(key)) is not None:
        return harder
    return SAMPLERS.get(key)


# --- minting --------------------------------------------------------------------------------


def _from_schema(schema: dict[str, Any], rng: random.Random) -> tuple[bool, Any]:
    if "enum" in schema:
        return True, rng.choice(schema["enum"])
    if schema.get("type") == "boolean":
        return True, rng.choice([True, False])
    if schema.get("type") == "integer" and "minimum" in schema and "maximum" in schema:
        return True, rng.randint(schema["minimum"], schema["maximum"])
    return False, None


def _draw(
    procedure_id: str, param: str, lang: Lang, rng: random.Random, schema: Any, level: Level
) -> Any:
    sampler = sampler_for(procedure_id, param, level)
    if sampler is not None:
        try:
            return sampler(rng, lang)
        except MissingCapability as error:
            raise Unmintable(procedure_id, param, f"sampler needs {error}") from error
    drawable, value = _from_schema(schema if isinstance(schema, dict) else {}, rng)
    if drawable:
        return value
    raise Unmintable(procedure_id, param, "no sampler and no uniformly drawable schema")


def rng_key(procedure_id: str, lang: Lang, seed: int, level: Level = "easy") -> str:
    """The string a row's generator is seeded with: easy's is the pre-level key, unchanged."""
    key = f"{seed}:{procedure_id}:{lang}"
    return key if level == "easy" else f"{key}:{level}"


def mint(procedure_id: str, lang: Lang, seed: int, level: Level = "easy") -> Instance:
    """Draw the row's placeholder parameters from `seed` at `level`.

    The generator is seeded with `rng_key`, `"{seed}:{procedure_id}:{lang}"` at easy and with
    `:{level}` appended above it (a string seed is hashed with SHA-512, so it is stable across
    processes), not shared across rows: a row's draw then depends only on its own key, never on
    which rows were minted before it, so adding, removing or reordering rows in the pool leaves
    every other row's instance unchanged, and the levels draw independently.
    """
    rng = random.Random(rng_key(procedure_id, lang, seed, level))
    return Instance(
        procedure_id=procedure_id,
        lang=lang,
        params=draw_params(procedure_id, lang, rng, level),
        seed=seed,
        origin="minted",
        level=level,
        word_floor=word_floor(procedure_id, level),
    )


def draw_params(procedure_id: str, lang: Lang, rng: random.Random, level: Level) -> dict[str, Any]:
    """The row's placeholder parameters drawn from `rng` at `level`, in sorted name order (what
    `mint` draws from its seeded generator; `composition` redraws a frame's with its own)."""
    names, properties = placeholder_schemas(procedure_id, lang)
    return {
        name: _draw(procedure_id, name, lang, rng, properties.get(name), level) for name in names
    }


#: Parameters a suite's prompt carries beside its template rather than in a placeholder: the
#: transform suite's source text (spec D9), shown in its own block after the task.
CHANNELS: dict[Suite, frozenset[str]] = {
    "constraints": frozenset(),
    "transforms": frozenset({"source"}),
    "lipograms": frozenset(),
    "chronogram": frozenset(),
    "vigilance": frozenset(),
    "turns": frozenset(),
    "positions": frozenset(),
}


@cache
def placeholder_schemas(
    procedure_id: str,
    lang: Lang,
    suite: Suite = "constraints",
    ladder: Ladder = "size",
    part: TurnPart | None = None,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """The row's placeholder names in `suite`'s template (`ladder`'s, for the lipogram suite;
    `part`'s, for the turns suite), sorted, less the suite's own (`suite_placeholders`, which
    name no parameter), and its parameters' JSON schemas (read only)."""
    procedure = get(procedure_id)
    text = template(procedure_id, lang, suite, ladder, part)
    if text is None:
        raise NoPromptTemplate(procedure_id, lang)
    names = sorted(set(placeholders(text)) - suite_placeholders(suite, ladder))
    schema = procedure.params_schema()
    for name in sorted(set(schema.get("required", ())) - set(names) - CHANNELS[suite]):
        # Ledger R18: a required value the hint cannot state (a `source` text, a data blob)
        # would make an unanswerable prompt, so the row cannot be minted in Phase 1. The
        # suite's channel (a transform's source) is carried beside the template instead.
        raise Unmintable(procedure_id, name, "required but not stated in the hint")
    return tuple(names), schema.get("properties", {})


def mintable_pool(lang: Lang = "en", level: Level = "easy") -> tuple[list[Row], list[Exclusion]]:
    """The Phase 1 pool with unmintable rows moved to the exclusions (`unmintable: <param>`),
    and at a harder `level` the rows whose setting there is not shown in `lang`
    (`levels.level_unproven`, spec D18; none in English)."""
    pool = phase1_pool(lang)
    rows: list[Row] = []
    excluded = list(pool.excluded)
    for row in pool.eligible:
        try:
            mint(row.procedure_id, lang, seed=0)
        except Unmintable as error:
            reason = f"unmintable: {error.param} ({error.reason})"
            excluded.append(Exclusion(procedure_id=row.procedure_id, reason=reason))
            continue
        if level_unproven(row.procedure_id, level, lang):
            reason = level_unproven_reason(level, lang)
            excluded.append(Exclusion(procedure_id=row.procedure_id, reason=reason))
            continue
        rows.append(row)
    return rows, excluded


def _unstated_non_default(procedure_id: str, params: dict[str, Any], stated: set[str]) -> bool:
    """Whether `params` sets a parameter the hint does not state away from its default.

    A required unstated parameter (a `source` text) has no default, so it always counts.
    """
    model = get(procedure_id).params_model()
    given = model.model_validate(params)
    return any(
        field.is_required() or getattr(given, name) != field.get_default(call_default_factory=True)
        for name, field in model.model_fields.items()
        if name not in stated
    )


@cache
def _fixture_instances(lang: Lang) -> dict[str, tuple[Instance, ...]]:
    """Every renderable fixture instance in `lang`, by procedure id; built once per process."""
    out: dict[str, list[Instance]] = {}
    for case in met_cases(lang):
        if not case.satisfied:
            continue
        text = template(case.procedure, lang)
        if text is None:
            continue
        # A placeholder the case leaves unset (or `None`) is one its checker infers from the
        # text (`snowball`'s `start`): the prompt cannot state it, so it cannot be rendered.
        stated = set(placeholders(text))
        if any(case.params.get(name) is None for name in stated):
            continue
        # Ruling R28: the prompt states only the placeholders, so a case that sets any other
        # parameter away from its default (`pangram`'s `perfect`) would be graded on a
        # stricter task than the model was given. Compared after validation, so a case that
        # spells out a default is kept.
        if _unstated_non_default(case.procedure, dict(case.params), stated):
            continue
        out.setdefault(case.procedure, []).append(
            Instance(
                procedure_id=case.procedure,
                lang=lang,
                params=dict(case.params),
                seed=None,
                origin="fixture",
            )
        )
    return {pid: tuple(instances) for pid, instances in out.items()}


def from_fixture(procedure_id: str, lang: Lang = "en") -> list[Instance]:
    """One instance per satisfied golden case of the row that the pack can check, whose
    prompt can be rendered (every hint placeholder set) and which leaves every parameter the
    hint does not state at its default (ruling R28); none if the row has no such case."""
    return list(_fixture_instances(lang).get(procedure_id, ()))
