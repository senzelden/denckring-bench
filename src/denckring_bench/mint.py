"""Benchmark instances, minted from a seed rather than stored (spec D2).

A task is `(procedure_id, params, lang, seed)`. The parameters that define it are the
placeholders of the row's prompt hint in `lang` (upstream ADR 0050): those are the only ones
the prompt can tell the model about, so every other parameter is left unset and the row's
default applies. Each placeholder is drawn, in sorted name order, by

1. a hand-written sampler registered for `(procedure_id, param)` in `SAMPLERS` (never for a
   parameter name alone: ruling R23);
2. else the row's JSON schema, where it is uniformly drawable: an `enum`, a `boolean`, or an
   `integer` with both `minimum` and `maximum`;
3. else `Unmintable`, which `mintable_pool` turns into an exclusion. Nothing defaults silently.

A row with a required parameter its hint does not state (a `source` text, a data blob) is
`Unmintable` too: without the value there is no task to check, and the prompt cannot carry it.

Words come from upstream's graded English lexicon (`LanguagePack.graded_words()`, SCOWL size
bands, vendored in the pinned `denckring-en-data`), so a draw is reproducible from the repo and
its pinned packages; `word_source(lang)` names that source for a run manifest.
"""

import random
from collections.abc import Callable
from functools import cache
from importlib.metadata import version
from typing import Any, Literal

from denckring.core.errors import MissingCapability, NoPromptHint
from denckring.core.hints import placeholders
from denckring.core.protocol import Lang
from denckring.core.registry import get
from denckring.lang import get_pack
from pydantic import BaseModel, ConfigDict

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


class Unmintable(Exception):
    """No sampler and no drawable schema for a placeholder parameter."""

    def __init__(self, procedure_id: str, param: str, reason: str) -> None:
        self.procedure_id = procedure_id
        self.param = param
        self.reason = reason
        super().__init__(f"{procedure_id}: cannot mint {param!r}: {reason}")


Sampler = Callable[[random.Random, Lang], Any]


# --- hand-written samplers ------------------------------------------------------------------


def _letter(rng: random.Random, lang: Lang) -> str:
    return rng.choice(get_pack(lang).alphabet())


def _vowel(rng: random.Random, lang: Lang) -> str:
    return rng.choice(sorted(get_pack(lang).vowels()))


def _consonants(lang: Lang) -> list[str]:
    pack = get_pack(lang)
    return [c for c in pack.alphabet() if c not in pack.vowels()]


def _consonant(rng: random.Random, lang: Lang) -> str:
    return rng.choice(_consonants(lang))


def _two_vowels(rng: random.Random, lang: Lang) -> str:
    return "".join(sorted(rng.sample(sorted(get_pack(lang).vowels()), 2)))


def _some_consonants(rng: random.Random, lang: Lang) -> str:
    return "".join(sorted(rng.sample(_consonants(lang), rng.randint(2, 3))))


@cache
def _words(lang: Lang, low: int, high: int) -> tuple[str, ...]:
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
        return rng.choice(_words(lang, low, high))

    return draw


_word = _word_of(*WORD_LENGTHS)


def _between(low: int, high: int) -> Sampler:
    def draw(rng: random.Random, lang: Lang) -> int:
        return rng.randint(low, high)

    return draw


def word_source(lang: Lang) -> str:
    """Where drawn words come from, for a run manifest: distribution, version and filter."""
    # Not on the `LanguagePack` protocol; a pack without data distributions ships its lexicon
    # inside `denckring` itself.
    names: tuple[str, ...] = getattr(get_pack(lang), "data_distributions", ()) or ("denckring",)
    dists = ",".join(f"{d}=={version(d)}" for d in names)
    low, high = WORD_LENGTHS
    return f"{dists}:graded_words:band<={WORD_BAND}:len{low}-{high}:ascii-lower"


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


# --- minting --------------------------------------------------------------------------------


def _from_schema(schema: dict[str, Any], rng: random.Random) -> tuple[bool, Any]:
    if "enum" in schema:
        return True, rng.choice(schema["enum"])
    if schema.get("type") == "boolean":
        return True, rng.choice([True, False])
    if schema.get("type") == "integer" and "minimum" in schema and "maximum" in schema:
        return True, rng.randint(schema["minimum"], schema["maximum"])
    return False, None


def _draw(procedure_id: str, param: str, lang: Lang, rng: random.Random, schema: Any) -> Any:
    sampler = SAMPLERS.get((procedure_id, param))
    if sampler is not None:
        try:
            return sampler(rng, lang)
        except MissingCapability as error:
            raise Unmintable(procedure_id, param, f"sampler needs {error}") from error
    drawable, value = _from_schema(schema if isinstance(schema, dict) else {}, rng)
    if drawable:
        return value
    raise Unmintable(procedure_id, param, "no sampler and no uniformly drawable schema")


def mint(procedure_id: str, lang: Lang, seed: int) -> Instance:
    """Draw the row's placeholder parameters from `seed`.

    The generator is seeded with `"{seed}:{procedure_id}:{lang}"` (a string seed is hashed
    with SHA-512, so it is stable across processes), not shared across rows: a row's draw then
    depends only on its own triple, never on which rows were minted before it, so adding,
    removing or reordering rows in the pool leaves every other row's instance unchanged.
    """
    procedure = get(procedure_id)
    template = procedure.meta.prompt_hints.get(lang)
    if template is None:
        raise NoPromptHint(procedure_id, lang)
    names = sorted(set(placeholders(template)))
    schema = procedure.params_schema()
    for name in sorted(set(schema.get("required", ())) - set(names)):
        # Ledger R18: a required value the hint cannot state (a `source` text, a data blob)
        # would make an unanswerable prompt, so the row cannot be minted in Phase 1.
        raise Unmintable(procedure_id, name, "required but not stated in the hint")
    properties = schema.get("properties", {})
    rng = random.Random(f"{seed}:{procedure_id}:{lang}")
    params = {name: _draw(procedure_id, name, lang, rng, properties.get(name)) for name in names}
    return Instance(procedure_id=procedure_id, lang=lang, params=params, seed=seed, origin="minted")


def mintable_pool(lang: Lang = "en") -> tuple[list[Row], list[Exclusion]]:
    """The Phase 1 pool with unmintable rows moved to the exclusions (`unmintable: <param>`)."""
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
        template = get(case.procedure).meta.prompt_hints.get(lang)
        if template is None:
            continue
        # A placeholder the case leaves unset (or `None`) is one its checker infers from the
        # text (`snowball`'s `start`): the prompt cannot state it, so it cannot be rendered.
        stated = set(placeholders(template))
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
