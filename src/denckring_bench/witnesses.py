"""Satisfiability witnesses: a text that meets an instance, built from its parameters (spec D4).

For every row whose medium and hard settings `data/levels.toml` marks `proven` or
`construction`, `witness(instance)` returns a text the row's checker accepts at the instance's
parameters and that meets the instance's word floor; a test checks that across many seeds at
every level, so the flag is evidence, not a claim. A `proven` row's witness is a golden case's
own text (`GOLDEN_ROWS`); every other witness is a construction.

A construction is judged as D4 judges a constructed fixture: it shows the setting is reachable
under the checker's reading, which is the reading the benchmark grades by. Most are lexicon
words chosen letter by letter and repeated to the floor, so they prove the constraint can be met
at that length, not that a model can meet it gracefully; the rows' draws at medium and hard are
chosen so that real vocabulary exists for them (`mint`, "harder draws").

The same witnesses answer for the offline fake at medium and hard (`fakes.witness_fake`).
"""

from collections.abc import Callable, Iterator
from functools import cache
from itertools import cycle, islice
from typing import Any

from denckring.core.protocol import Lang
from denckring.core.registry import get
from denckring.lang import get_pack

from denckring_bench.mint import Instance, lexicon
from denckring_bench.tiers import met_cases

#: The length of a witness where the instance has no floor.
DEFAULT_WORDS = 12

Witness = Callable[[Instance], str | None]

#: A witness that always has a text (or raises `NoWitness`).
Construction = Callable[[Instance], str]


class NoWitness(LookupError):
    """The construction found no material for this instance (no word of a needed shape)."""


@cache
def _all_words(lang: Lang) -> tuple[str, ...]:
    """The pack's whole graded lexicon, ASCII lower-case letters only, sorted."""
    table = get_pack(lang).graded_words()
    return tuple(sorted(w for w in table if w.isascii() and w.isalpha() and w.islower()))


def _words(lang: Lang, keep: Callable[[str], bool], *, least: int = 1) -> list[str]:
    """Words satisfying `keep`: everyday ones first, then the rest of the lexicon if fewer than
    `least` everyday ones qualify. `NoWitness` if none does."""
    found = [w for w in lexicon(lang) if keep(w)]
    if len(found) < least:
        common = set(found)
        found += [w for w in _all_words(lang) if keep(w) and w not in common]
    if not found:
        raise NoWitness("no lexicon word of the needed shape")
    return found


def _target(instance: Instance) -> int:
    return instance.word_floor or DEFAULT_WORDS


def _params(instance: Instance) -> dict[str, Any]:
    """The instance's parameters with every default filled in, as the checker sees them."""
    return dict(get(instance.procedure_id).parse_params(dict(instance.params)))


def _run(words: list[str], count: int) -> list[str]:
    return list(islice(cycle(words), count))


def _sentence(words: list[str]) -> str:
    return " ".join(words) + "."


def _prose(keep: Callable[[str], bool]) -> Construction:
    """Words that each satisfy `keep`, repeated to the floor, as one sentence."""

    def build(instance: Instance) -> str:
        words = _words(instance.lang, keep, least=12)
        return _sentence(_run(words, _target(instance)))

    return build


def _vowels(lang: Lang) -> frozenset[str]:
    return get_pack(lang).vowels()


def _filler(lang: Lang) -> list[str]:
    return list(lexicon(lang)[:200])


def _lines(lines: Iterator[str], count: int, lang: Lang) -> str:
    """Lines from `lines` until they hold at least `count` words."""
    out: list[str] = []
    words = 0
    while words < count:
        line = next(lines)
        out.append(line)
        words += len(get_pack(lang).tokenize(line))
    return "\n".join(out)


_met_cases = cache(met_cases)


def _golden_text(procedure_id: str, lang: Lang, **params: Any) -> str:
    """The first satisfied golden case of the row with these params, external ones first."""
    cases = [
        c
        for c in _met_cases(lang)
        if c.procedure == procedure_id and c.satisfied and dict(c.params) == params
    ]
    cases.sort(key=lambda c: c.provenance != "external")
    if not cases:
        raise NoWitness(f"no satisfied golden case of {procedure_id} with {params}")
    return cases[0].text


# --- per-row constructions ------------------------------------------------------------------


def _lipogram(instance: Instance) -> str:
    forbidden = str(_params(instance)["forbidden"]).lower()
    return _prose(lambda w: forbidden not in w)(instance)


def _univocalic(instance: Instance) -> str:
    vowel = str(_params(instance)["vowel"])
    vowels = _vowels(instance.lang)
    return _prose(lambda w: set(w) & vowels == {vowel})(instance)


def _bivocalic(instance: Instance) -> str:
    allowed = set(str(_params(instance)["vowels"]))
    vowels = _vowels(instance.lang)
    return _prose(lambda w: bool(set(w) & vowels) and set(w) & vowels <= allowed)(instance)


def _monoconsonantal(instance: Instance) -> str:
    consonant = str(_params(instance)["consonant"])
    vowels = _vowels(instance.lang)
    return _prose(lambda w: set(w) - vowels == {consonant})(instance)


def _consonantal_lipogram(instance: Instance) -> str:
    forbidden = set(str(_params(instance)["forbidden"]))
    return _prose(lambda w: not set(w) & forbidden)(instance)


def _prisoners(instance: Instance) -> str:
    pack = get_pack(instance.lang)
    return _prose(lambda w: not any(pack.exceeds_x_height(c) for c in w))(instance)


def _tautogram(instance: Instance) -> str:
    initial = str(_params(instance)["initial"]).lower()
    return _prose(lambda w: w.startswith(initial))(instance)


def _homoteleuton(instance: Instance) -> str:
    final = str(_params(instance)["final"]).lower()
    return _prose(lambda w: w.endswith(final))(instance)


def _liponym(instance: Instance) -> str:
    forbidden = str(_params(instance)["forbidden"]).lower()
    return _prose(lambda w: w != forbidden)(instance)


def _only_letters_of(key: str) -> Construction:
    """Words using only the letters of the parameter `key`, the word itself first, so every
    letter is used at least once (`letter_bank`) and none outside it (`beau_present`)."""

    def build(instance: Instance) -> str:
        source = str(_params(instance)[key]).lower()
        letters = set(source)
        words = [source] + [
            w for w in _words(instance.lang, lambda w: set(w) <= letters) if w != source
        ]
        return _sentence(_run(words, _target(instance)))

    return build


@cache
def _cover(lang: Lang, letters: frozenset[str], forbidden: str = "") -> tuple[str, ...]:
    """Words without any letter of `forbidden` that together contain every letter of
    `letters`, chosen greedily (most new letters first, then the shortest, then alphabetical)."""
    words = [w for w in _all_words(lang) if not set(w) & set(forbidden)]
    left = set(letters)
    chosen: list[str] = []
    while left:
        best = min(words, key=lambda w: (-len(set(w) & left), len(w), w))
        if not set(best) & left:
            raise NoWitness(f"no word supplies {sorted(left)}")
        chosen.append(best)
        left -= set(best)
    return tuple(chosen)


def _pangram(instance: Instance) -> str:
    alphabet = set(get_pack(instance.lang).alphabet())
    cover = list(_cover(instance.lang, frozenset(alphabet)))
    return _sentence(cover + _run(_filler(instance.lang), max(0, _target(instance) - len(cover))))


def _pangrammatic_lipogram(instance: Instance) -> str:
    forbidden = str(_params(instance)["forbidden"]).lower()
    alphabet = set(get_pack(instance.lang).alphabet()) - {forbidden}
    cover = list(_cover(instance.lang, frozenset(alphabet), forbidden))
    rest = _words(instance.lang, lambda w: forbidden not in w, least=12)
    return _sentence(cover + _run(rest, max(0, _target(instance) - len(cover))))


def _alphabetical(instance: Instance) -> str:
    words = sorted(set(lexicon(instance.lang)))
    count = _target(instance)
    step = max(1, len(words) // count)
    return _sentence(words[::step][:count])


def _single_sentence(instance: Instance) -> str:
    return _sentence(_run(_filler(instance.lang), _target(instance)))


def _palindrome(instance: Instance) -> str:
    unit = _params(instance)["unit"]
    half = _target(instance) // 2 + 1
    if unit == "letter":
        words = _words(instance.lang, lambda w: len(w) > 1 and w == w[::-1])
    else:
        words = _filler(instance.lang)
    run = _run(words, half)
    return _sentence(run + run[::-1])


def _semordnilap(instance: Instance) -> str:
    pack = get_pack(instance.lang)
    words = _words(instance.lang, lambda w: w != w[::-1] and pack.is_word(w[::-1]), least=12)
    return " ".join(_run(words, _target(instance)))


def _tautonym(instance: Instance) -> str:
    def doubled(w: str) -> bool:
        half = len(w) // 2
        return len(w) % 2 == 0 and half > 0 and w[:half] == w[half:]

    return " ".join(_run(_words(instance.lang, doubled, least=12), _target(instance)))


def _one_letter_apart(a: str, b: str) -> bool:
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) == 1


@cache
def _swaps(lang: Lang) -> tuple[tuple[str, str], ...]:
    """Disjoint pairs of everyday four-letter words one letter apart, in lexicon order."""
    words = [w for w in lexicon(lang) if len(w) == 4]
    used: set[str] = set()
    pairs: list[tuple[str, str]] = []
    for a in words:
        if a in used:
            continue
        b = next((w for w in words if w not in used and w != a and _one_letter_apart(a, w)), None)
        if b is not None:
            pairs.append((a, b))
            used |= {a, b}
    return tuple(pairs)


def _word_ladder(instance: Instance) -> str:
    a, b = _swaps(instance.lang)[0]
    return " ".join(_run([a, b], _target(instance)))


def _paragram(instance: Instance) -> str:
    minimum = int(_params(instance)["minimum"])
    pairs = _swaps(instance.lang)[: max(minimum, 1)]
    if len(pairs) < minimum:
        raise NoWitness(f"only {len(pairs)} disjoint swaps")
    words = [w for pair in pairs for w in pair]
    return _sentence(words + _run(["and"], max(0, _target(instance) - len(words))))


def _tmesis(instance: Instance) -> str:
    minimum = int(_params(instance)["minimum"])
    split = _golden_text("tmesis", instance.lang)
    runs = [split] * minimum
    rest = _run(["and", "so"], max(0, _target(instance) - 3 * minimum))
    return _sentence(runs + rest)


def _sentence_lengths(instance: Instance, lengths: Iterator[int]) -> str:
    filler = cycle(_filler(instance.lang))
    sentences: list[str] = []
    words = 0
    while words < _target(instance) or len(sentences) < 2:
        size = next(lengths)
        sentences.append(_sentence(list(islice(filler, size))).capitalize())
        words += size
    return " ".join(sentences)


def _sentence_length_constraint(instance: Instance) -> str:
    size = int(_params(instance)["words"])
    return _sentence_lengths(instance, cycle([size]))


def _snowball_sentence(instance: Instance) -> str:
    params = _params(instance)
    start, step = int(params["start"]), int(params["step"])
    return _sentence_lengths(instance, (start + k * step for k in range(10_000)))


def _lined(
    first: Callable[[Instance, int], str], rest: list[str], *, last: bool = False
) -> Construction:
    """Lines of `rest` with `first(instance, i)` at the start (or with `last`, at the end)."""

    def build(instance: Instance) -> str:
        def lines() -> Iterator[str]:
            for i in range(10_000):
                word = first(instance, i)
                yield " ".join([*rest, word] if last else [word, *rest])

        return _lines(lines(), _target(instance), instance.lang)

    return build


def _anaphora(instance: Instance) -> str:
    opening = str(_params(instance)["opening"])
    return _lined(lambda _i, _n: opening, ["we", "go", "on"])(instance)


def _epistrophe(instance: Instance) -> str:
    closing = str(_params(instance)["closing"])
    return _lined(lambda _i, _n: closing, ["we", "go", "on"], last=True)(instance)


def _initial_word(lang: Lang, letter: str) -> str:
    return _words(lang, lambda w: w.startswith(letter))[0]


def _final_word(lang: Lang, letter: str) -> str:
    """A word ending in `letter`, or the letter itself, which the checkers count as a word."""
    try:
        return _words(lang, lambda w: w.endswith(letter) and len(w) > 1)[0]
    except NoWitness:
        return letter


def _abecedarian(instance: Instance) -> str:
    params = _params(instance)
    alphabet = get_pack(instance.lang).alphabet()
    start = alphabet.index(str(params["start"]).lower())

    def word(_instance: Instance, i: int) -> str:
        return _initial_word(instance.lang, alphabet[(start + i) % len(alphabet)])

    if params["unit"] == "word":
        return _sentence([word(instance, i) for i in range(max(_target(instance), 2))])
    return _lined(word, ["we", "go", "on"])(instance)


def _alliterative_verse(instance: Instance) -> str:
    minimum = int(_params(instance)["minimum"])
    words = _words(instance.lang, lambda w: w.startswith("s"))
    line = " ".join(words[: max(minimum, 2) + 1])
    return _lines(cycle([line]), _target(instance), instance.lang)


def _acrostic(instance: Instance) -> str:
    params = _params(instance)
    words = [_initial_word(instance.lang, c) for c in str(params["target"]).lower()]
    if params["unit"] == "word":
        return " ".join(words)
    return "\n".join(f"{w} we go" for w in words)


def _telestich(instance: Instance) -> str:
    params = _params(instance)
    words = [_final_word(instance.lang, c) for c in str(params["target"]).lower()]
    if params["unit"] == "word":
        return " ".join(words)
    return "\n".join(f"we go {w}" for w in words)


def _double_acrostic(instance: Instance) -> str:
    params = _params(instance)
    first, last = str(params["first"]).lower(), str(params["last"]).lower()
    return "\n".join(
        f"{_initial_word(instance.lang, a)} and {_final_word(instance.lang, b)}"
        for a, b in zip(first, last, strict=True)
    )


def _belle_absente(instance: Instance) -> str:
    alphabet = set(get_pack(instance.lang).alphabet())
    lines = []
    for letter in str(_params(instance)["name"]).lower():
        cover = _cover(instance.lang, frozenset(alphabet - {letter}), letter)
        lines.append(" ".join(cover))
    return "\n".join(lines)


def _without(letter: str) -> Callable[[str], bool]:
    return lambda word: letter not in word


def _serial_lipogram(instance: Instance) -> str:
    params = _params(instance)
    alphabet = get_pack(instance.lang).alphabet()
    start = alphabet.index(str(params["start"]).lower())
    units = []
    for i in range(len(alphabet)):
        letter = alphabet[(start + i) % len(alphabet)]
        units.append(_sentence(_words(instance.lang, _without(letter))[:4]))
    return ("\n\n" if params["unit"] == "paragraph" else "\n").join(units)


def _pantoum(instance: Instance) -> str:
    filler = cycle(_filler(instance.lang))

    def fresh() -> str:
        return " ".join(islice(filler, 5))

    stanzas = [[fresh(), fresh(), fresh(), fresh()]]
    while sum(len(line.split()) for s in stanzas for line in s) < _target(instance):
        prev = stanzas[-1]
        stanzas.append([prev[1], fresh(), prev[3], fresh()])
    return "\n\n".join("\n".join(s) for s in stanzas)


#: Roman numeral letters, largest first, each with an everyday word holding it and no other.
_NUMERAL_WORDS: tuple[tuple[int, str], ...] = (
    (1000, "me"),
    (500, "do"),
    (100, "cat"),
    (50, "leg"),
    (10, "tax"),
    (5, "vow"),
    (1, "I"),
)


def _chronogram(instance: Instance) -> str:
    left = int(_params(instance)["year"])
    words = []
    for value, word in _NUMERAL_WORDS:
        count, left = divmod(left, value)
        words += [word] * count
    return " ".join(words)


def _of_length(lang: Lang, size: int) -> str:
    return _words(lang, lambda w: len(w) == size)[0]


def _snowball(instance: Instance) -> str:
    params = _params(instance)
    start, step = int(params["start"]), int(params["step"])
    return _sentence([_of_length(instance.lang, start + k * step) for k in range(3)])


def _reverse_snowball(instance: Instance) -> str:
    params = _params(instance)
    start, step = int(params["start"]), int(params["step"])
    sizes = range(start, 0, step)
    return _sentence([_of_length(instance.lang, n) for n in sizes])


def _charade(instance: Instance) -> str | None:
    parts = int(_params(instance)["parts"])
    if parts == 2:
        return _golden_text("charade", instance.lang, parts=2)
    if parts == 3:
        return "together"
    return None


def _golden(procedure_id: str, **params: Any) -> Construction:
    def build(instance: Instance) -> str:
        return _golden_text(procedure_id, instance.lang, **params)

    return build


#: The rows whose witness is a golden case's own text: their flag may be `proven`.
GOLDEN_ROWS: frozenset[str] = frozenset(
    {
        "eodermdrome",
        "heterogram",
        "pangrammatic_window",
        "sator_square",
        "sestina",
        "supervocalic",
        "word_square",
    }
)

WITNESSES: dict[str, Witness] = {
    "abecedarian": _abecedarian,
    "acrostic": _acrostic,
    "alliterative_verse": _alliterative_verse,
    "alphabetical_sentence": _alphabetical,
    "anaphora": _anaphora,
    "beau_present": _only_letters_of("name"),
    "belle_absente": _belle_absente,
    "bivocalic": _bivocalic,
    "charade": _charade,
    "chronogram": _chronogram,
    "consonantal_lipogram": _consonantal_lipogram,
    "double_acrostic": _double_acrostic,
    "eodermdrome": _golden("eodermdrome"),
    "epistrophe": _epistrophe,
    "heterogram": _golden("heterogram"),
    "homoteleuton": _homoteleuton,
    "letter_bank": _only_letters_of("bank"),
    "lipogram": _lipogram,
    "liponym": _liponym,
    "monoconsonantal": _monoconsonantal,
    "palindrome": _palindrome,
    "pangram": _pangram,
    "pangrammatic_lipogram": _pangrammatic_lipogram,
    # The perfect pangram (26 letters) fits every window the schema allows.
    "pangrammatic_window": _golden("pangram", perfect=True),
    "pantoum": _pantoum,
    "paragram": _paragram,
    "prisoners_constraint": _prisoners,
    "reverse_snowball": _reverse_snowball,
    "sator_square": _golden("sator_square"),
    "semordnilap": _semordnilap,
    "sentence_length_constraint": _sentence_length_constraint,
    "serial_lipogram": _serial_lipogram,
    "sestina": _golden("sestina"),
    "single_sentence": _single_sentence,
    "snowball": _snowball,
    "snowball_sentence": _snowball_sentence,
    "supervocalic": _golden("supervocalic"),
    "tautogram": _tautogram,
    "tautonym": _tautonym,
    "telestich": _telestich,
    "tmesis": _tmesis,
    "univocalic": _univocalic,
    "word_ladder": _word_ladder,
    "word_square": _golden("word_square"),
}


def witness(instance: Instance) -> str | None:
    """A text meeting `instance` (checker and floor), or `None` if the bench has none for it."""
    build = WITNESSES.get(instance.procedure_id)
    if build is None:
        return None
    try:
        return build(instance)
    except NoWitness:
        return None
