"""The transform suite: rewrite a given source text by a mechanical rule (spec D9).

A transform instance is a row, its parameters and a source text, all drawn from the instance's
seed. The source is lines of `LINE_WORDS` everyday lexicon words (the words `mint` draws
targets from, `WORD_LENGTHS` letters), `SOURCE_WORDS[level]` words in all: the level is the
source's length, and the last line holds what is left. Nothing in it is memorisable or under
licence, and it is reproducible from the lock file.

Each row's other parameters are drawn after its source, from the same generator
(`rng_key`, as `mint` keys a row): `every_nth_word`'s `n`, `column_reading`'s `column` and
`n_plus_7`'s `offset` uniformly in `INT_RANGES`; `slenderizing`'s letter from the source's
letters weighted by occurrence, so a copy never passes and a near-copy is rare. `n_plus_7`
first draws its dictionary, a sorted list of
`DICTIONARY_SIZE` nouns from the pack's noun list that are everyday lexicon words, which the
prompt prints; every source line then holds `DICTIONARY_WORDS_PER_LINE` of them at drawn
positions, the other words coming from the lexicon less every pack noun, so each noun in the
source is a printed one. Its checker reads
`ambiguous_nouns="strict"` (`FIXED_PARAMS`), so an unchanged listed word fails, as the template
says.

**Proof.** `denckring.apply` on the source is the instance's answer, and minting checks it:
a minted instance whose `apply` output fails its own checker raises `TransformMismatch`, never a
redraw (a row that did so on synthetic sources would be dropped from `TRANSFORM_ROWS`, with its
evidence; none does at denckring 0.3.1, 60 seeds per level).
"""

import hashlib
import json
import random
from functools import cache
from typing import Any

from denckring import apply, check
from denckring.core.protocol import Lang
from denckring.core.registry import get
from denckring.lang import get_pack

from denckring_bench.levels import Level
from denckring_bench.mint import (
    CHANNELS,
    WORD_LENGTHS,
    Instance,
    Unmintable,
    placeholder_schemas,
    rng_key,
    words_between,
)
from denckring_bench.mint import word_source as mint_word_source
from denckring_bench.templates import NoPromptTemplate
from denckring_bench.tiers import Exclusion, Row

#: The suite's rows (spec D9), sorted.
TRANSFORM_ROWS: tuple[str, ...] = (
    "boustrophedon",
    "column_reading",
    "every_nth_word",
    "haikuization",
    "n_plus_7",
    "slenderizing",
)

#: The source's length in words at each level.
SOURCE_WORDS: dict[Level, int] = {"easy": 40, "medium": 120, "hard": 300}

#: Words per source line; the last line holds the remainder.
LINE_WORDS = 8

#: Integer parameters, inclusive, within each schema's bounds (a test holds them there). `n` is
#: at least 3, so a copy never passes and some words are dropped between kept ones; a column
#: is any word of a full line.
INT_RANGES: dict[tuple[str, str], tuple[int, int]] = {
    ("every_nth_word", "n"): (3, 10),
    ("column_reading", "column"): (1, LINE_WORDS),
    ("n_plus_7", "offset"): (3, 11),
}

#: How many nouns N+7's printed dictionary lists, inclusive.
DICTIONARY_SIZE: tuple[int, int] = (30, 60)

#: Dictionary words placed in every source line of an N+7 instance.
DICTIONARY_WORDS_PER_LINE = 2

#: Parameters set, not drawn: N+7's checker fails an unchanged listed word (its default, `free`,
#: passes a copied source).
FIXED_PARAMS: dict[str, dict[str, Any]] = {"n_plus_7": {"ambiguous_nouns": "strict"}}

#: The channel parameter the wrapper shows beside the template.
CHANNEL: frozenset[str] = CHANNELS["transforms"]


class TransformMismatch(Exception):
    """`denckring.apply`'s output failed its own checker on a minted instance (spec D9)."""


def word_data_digest(lang: Lang) -> str:
    """The SHA-256 of the words a source and an N+7 dictionary are drawn from, so a change in the
    upstream word data changes the pinned constants and cues a version bump."""
    words = [list(source_vocabulary(lang)), list(dictionary_nouns(lang))]
    return hashlib.sha256(json.dumps(words).encode()).hexdigest()


def drawing_constants() -> dict[str, Any]:
    """What the draws depend on beyond the code, for the version pin (`TRANSFORM_TEMPLATE_
    VERSION`), the English word data's content included."""
    return {
        "word_data_sha256": {"en": word_data_digest("en")},
        "rows": list(TRANSFORM_ROWS),
        "source_words": dict(SOURCE_WORDS),
        "line_words": LINE_WORDS,
        "word_lengths": list(WORD_LENGTHS),
        "int_ranges": {f"{pid}.{name}": list(r) for (pid, name), r in INT_RANGES.items()},
        "dictionary_size": list(DICTIONARY_SIZE),
        "dictionary_words_per_line": DICTIONARY_WORDS_PER_LINE,
        "fixed": FIXED_PARAMS,
    }


def source_vocabulary(lang: Lang) -> tuple[str, ...]:
    """The words a source is drawn from: everyday lexicon words of `WORD_LENGTHS` letters."""
    return words_between(lang, *WORD_LENGTHS)


@cache
def dictionary_nouns(lang: Lang) -> tuple[str, ...]:
    """The words an N+7 dictionary is drawn from: source words the pack lists as nouns."""
    nouns = set(get_pack(lang).nouns())
    return tuple(w for w in source_vocabulary(lang) if w in nouns)


def word_source(lang: Lang) -> str:
    """Where a transform run's words come from, for its manifest."""
    return f"{mint_word_source(lang)}+n_plus_7-dictionary:pack-nouns"


def generate_source(
    rng: random.Random, lang: Lang, words: int, dictionary: list[str] | None = None
) -> str:
    """`words` words in lines of `LINE_WORDS`, single-spaced; with `dictionary`, each line
    holds `DICTIONARY_WORDS_PER_LINE` of its words and the rest are no nouns of the pack at all,
    so every noun in the source is printed (spec D9)."""
    pool = list(source_vocabulary(lang))
    if dictionary:
        nouns = set(get_pack(lang).nouns())
        pool = [w for w in pool if w not in nouns]
    lines: list[str] = []
    for start in range(0, words, LINE_WORDS):
        count = min(LINE_WORDS, words - start)
        line = [rng.choice(pool) for _ in range(count)]
        if dictionary:
            for position in rng.sample(range(count), min(DICTIONARY_WORDS_PER_LINE, count)):
                line[position] = rng.choice(dictionary)
        lines.append(" ".join(line))
    return "\n".join(lines)


def _draw(procedure_id: str, lang: Lang, rng: random.Random, level: Level) -> dict[str, Any]:
    """The row's source and parameters, in a fixed order from `rng`."""
    words = SOURCE_WORDS[level]
    params: dict[str, Any] = {}
    if procedure_id == "n_plus_7":
        dictionary = sorted(rng.sample(dictionary_nouns(lang), rng.randint(*DICTIONARY_SIZE)))
        params["source"] = generate_source(rng, lang, words, dictionary)
        params["dictionary"] = dictionary
    else:
        params["source"] = generate_source(rng, lang, words)
    if procedure_id == "slenderizing":
        # Weighted by occurrence: a letter the source holds once would make a near-copy.
        params["deleted"] = rng.choice([c for c in params["source"] if c.isalpha()])
    for (pid, name), (low, high) in INT_RANGES.items():
        if pid == procedure_id:
            params[name] = rng.randint(low, high)
    return {**params, **FIXED_PARAMS.get(procedure_id, {})}


def mint_transform(procedure_id: str, lang: Lang, seed: int, level: Level = "easy") -> Instance:
    """The row's transform instance for `seed` at `level`, proven by `apply` (`prove`).

    The generator is keyed as `mint` keys a row (`rng_key`), so a row's instance depends only
    on its own key. The instance's parameters are exactly its template's placeholders, the
    channel and the row's fixed settings; anything else is a bench bug and raises.
    """
    names, _ = placeholder_schemas(procedure_id, lang, "transforms")
    params = _draw(
        procedure_id, lang, random.Random(rng_key(procedure_id, lang, seed, level)), level
    )
    drawn = set(params) - CHANNEL - set(FIXED_PARAMS.get(procedure_id, {}))
    if missing := sorted(set(names) - drawn):
        raise Unmintable(procedure_id, missing[0], "no transform draw for the placeholder")
    if extra := sorted(drawn - set(names)):
        raise ValueError(f"{procedure_id}: drawn {extra}, which its template does not state")
    instance = Instance(
        procedure_id=procedure_id,
        lang=lang,
        params=params,
        seed=seed,
        origin="minted",
        level=level,
        suite="transforms",
    )
    prove(instance)
    return instance


def answer(instance: Instance) -> str:
    """The instance's one right answer: `denckring.apply` on its source."""
    params = {k: v for k, v in instance.params.items() if k not in CHANNEL}
    return apply(instance.procedure_id, instance.params["source"], lang=instance.lang, **params)


def prove(instance: Instance) -> str:
    """`answer(instance)`, checked by the row's own checker; `TransformMismatch` if it fails."""
    text = answer(instance)
    report = check(instance.procedure_id, text, lang=instance.lang, **instance.params)
    if not report.satisfied:
        raise TransformMismatch(
            f"{instance.procedure_id} (seed {instance.seed}, {instance.level}): apply's output "
            f"scores {report.score:.3f} on its own checker: {report.violations[:3]}"
        )
    return text


def graded_text(text: str) -> str:
    """The text a transform answer is graded on (ruling R74): each line of the extraction
    stripped of the whitespace at its edges, nothing else changed. The record keeps the raw
    extraction; this is a pure function of it."""
    return "\n".join(line.strip() for line in text.split("\n"))


def raw_text_offset(text: str, offset: int) -> int:
    """The offset in the raw extraction `text` of `offset` into `graded_text(text)` (review M1):
    a character keeps its place within its line; a line's end (its newline, or the text's end)
    maps to the raw line's end, after any trailing whitespace; an offset past the end maps to
    the raw text's end. Repair feedback points into the model's own text with it."""
    graded_start = raw_start = 0
    for line in text.split("\n"):
        stripped = line.strip()
        into = offset - graded_start
        if into < len(stripped):
            return raw_start + len(line) - len(line.lstrip()) + into
        if into == len(stripped):
            return raw_start + len(line)
        graded_start += len(stripped) + 1
        raw_start += len(line) + 1
    return len(text)


def transform_rows(lang: Lang) -> tuple[list[Row], list[Exclusion]]:
    """The suite's rows in `lang`, sorted, and the ones it cannot offer there, with why.

    A row's existence proof is `apply`, per instance, so it is never external.
    """
    capabilities = get_pack(lang).capabilities
    rows: list[Row] = []
    excluded: list[Exclusion] = []
    for pid in TRANSFORM_ROWS:
        meta = get(pid).meta
        reason: str | None = None
        if lang not in meta.languages:
            reason = f"language: not offered in {lang}"
        elif missing := sorted(set(meta.requires) - capabilities):
            reason = f"missing_capability: pack lacks {', '.join(missing)}"
        else:
            try:
                placeholder_schemas(pid, lang, "transforms")
            except NoPromptTemplate:
                reason = f"no_prompt_hint: no {lang} transform template"
            except Unmintable as error:
                reason = f"unmintable: {error.param} ({error.reason})"
        if reason is not None:
            excluded.append(Exclusion(procedure_id=pid, reason=reason))
            continue
        rows.append(Row(procedure_id=pid, family=str(meta.family), external_proof=False))
    return rows, excluded
