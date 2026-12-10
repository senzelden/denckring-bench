"""Composition: one text, several constraints at once (spec D8).

`data/composition.toml` gives every pool row a role:

- `lexical`: its checker constrains each word alone, so the words it admits can be listed: a
  lipogram, a univocalic, a tautogram. `admissible` lists them from the checker.
- `frame`: its checker constrains lines, sentences or positions, and its construction
  (`witnesses.FRAMES`) builds from any vocabulary: an acrostic, an anaphora, a sentence length.
- `solo`: not composed.

A composite is k distinct rows, at most one a frame, the rest lexical (`allowed_shape`). The
file also lists the (frame, lexical) and lexical pairs excluded at a level, each with the share
of 60 seeds at that level that yields a usable composite (`tests/test_composition.py` measures
it: a pair under one half is excluded, and an excluded pair at or above it is stale).

Each lexical component must remove at least `REDUNDANCY_SHARE` of the everyday words the
others admit (`redundant`); a frame admits every word, so beside a frame alone a lexical
component must remove a tenth of the lexicon. `composite_witness` builds a text meeting every
component and the floor from the lexical components' shared vocabulary (at least
`MIN_USABLE_WORDS` words), handed to the frame's construction or joined as prose, and checks
it with every component's checker. Drawing and redrawing composites is the caller's (K2).
"""

import hashlib
import json
import random
import tomllib
from bisect import bisect_right
from collections.abc import Collection, Sequence
from functools import cache
from itertools import combinations, cycle, islice
from pathlib import Path
from typing import Literal

from denckring import Lang, check, get
from pydantic import BaseModel, ConfigDict, model_validator

from denckring_bench.levels import LEVELS, Level, count_words
from denckring_bench.mint import MIN_USABLE_WORDS, Instance, draw_params, lexicon, mint
from denckring_bench.templates import MalformedTemplateFile, data_dir, param_roles
from denckring_bench.witnesses import DEFAULT_WORDS, FRAMES, NoWitness

Role = Literal["lexical", "frame", "solo"]

#: Each lexical component must remove at least this share of the words the others admit.
REDUNDANCY_SHARE = 0.1

#: A pair whose share of seeds yielding a usable composite is under this is excluded.
MIN_PAIR_SHARE = 0.5


class RowRole(BaseModel):
    """One pool row's entry in `data/composition.toml`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Role
    #: One line: why the row has its role.
    reason: str


class ExcludedPair(BaseModel):
    """A (frame, lexical) or lexical pair excluded at the levels its shares name."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: tuple[str, str]
    #: The measured share of seeds yielding a usable composite, at each level it is excluded.
    shares: dict[Level, float]
    #: One line: why so few draws compose.
    reason: str

    @model_validator(mode="after")
    def _sorted_and_measured(self) -> "ExcludedPair":
        if self.rows[0] >= self.rows[1]:
            raise ValueError(f"rows must be two distinct ids in sorted order: {self.rows}")
        if not self.shares:
            raise ValueError("an excluded pair names at least one level")
        for level, share in self.shares.items():
            if not 0 <= share < MIN_PAIR_SHARE:
                raise ValueError(f"{level}: a share of {share} is no reason to exclude")
        return self


class Composition(BaseModel):
    """The parsed `data/composition.toml`."""

    model_config = ConfigDict(frozen=True)

    roles: dict[str, RowRole]
    excluded: tuple[ExcludedPair, ...]


def _one_line(text: str) -> bool:
    return "\n" not in text and bool(text.strip())


def parse_composition(text: str, where: str) -> Composition:
    """A composition file's text: `[rows.<id>]` tables and `[[excluded]]` entries only."""
    data = tomllib.loads(text)
    if not set(data) <= {"rows", "excluded"} or not isinstance(data.get("rows"), dict):
        raise MalformedTemplateFile(f"{where}: expected [rows.<id>] tables and [[excluded]]")
    roles: dict[str, RowRole] = {}
    for pid, table in data["rows"].items():
        try:
            roles[pid] = RowRole.model_validate(table)
        except ValueError as error:
            raise MalformedTemplateFile(f"{where}: rows.{pid}: {error}") from error
        if not _one_line(roles[pid].reason):
            raise MalformedTemplateFile(f"{where}: rows.{pid}.reason: expected one line")
    excluded: list[ExcludedPair] = []
    seen: set[tuple[str, str]] = set()
    for i, table in enumerate(data.get("excluded", [])):
        try:
            pair = ExcludedPair.model_validate(table)
        except ValueError as error:
            raise MalformedTemplateFile(f"{where}: excluded[{i}]: {error}") from error
        if not _one_line(pair.reason):
            raise MalformedTemplateFile(f"{where}: excluded[{i}].reason: expected one line")
        if pair.rows in seen:
            raise MalformedTemplateFile(f"{where}: excluded[{i}]: {pair.rows} listed twice")
        seen.add(pair.rows)
        kinds = sorted(roles[r].role if r in roles else "unclassified" for r in pair.rows)
        if kinds not in (["frame", "lexical"], ["lexical", "lexical"]):
            raise MalformedTemplateFile(f"{where}: excluded[{i}]: {pair.rows} are {kinds}")
        excluded.append(pair)
    return Composition(roles=roles, excluded=tuple(excluded))


def _composition_file() -> str:
    return data_dir().joinpath("composition.toml").read_text(encoding="utf-8")


@cache
def composition() -> Composition:
    """The packaged composition data."""
    return parse_composition(_composition_file(), "composition.toml")


def drawing_constants() -> dict[str, object]:
    """The code constants a composite's draw reads, by name (read when called): with the data
    file they pin how composites are drawn, redrawn, conditioned and proven."""
    return {
        "COMPOSE_SIZES": list(COMPOSE_SIZES),
        "COMPOSITE_DRAW_VERSION": COMPOSITE_DRAW_VERSION,
        "DEFAULT_WORDS": DEFAULT_WORDS,
        "FRAME_ATTEMPTS": FRAME_ATTEMPTS,
        "MAX_COMPOSITE_ATTEMPTS": MAX_COMPOSITE_ATTEMPTS,
        "MIN_PAIR_SHARE": MIN_PAIR_SHARE,
        "MIN_USABLE_WORDS": MIN_USABLE_WORDS,
        "REDUNDANCY_SHARE": REDUNDANCY_SHARE,
    }


def composition_version() -> str:
    """The SHA-256 of `data/composition.toml` and `drawing_constants()`, for a run manifest.

    The drawing code (the samplers, the constructions) is covered through
    `COMPOSITE_DRAW_VERSION`, which a committed snapshot of drawn composites holds to the code;
    the checkers are pinned by the denckring provenance."""
    constants = json.dumps(drawing_constants(), sort_keys=True)
    return hashlib.sha256(f"{_composition_file()}\0{constants}".encode()).hexdigest()


def role(procedure_id: str) -> Role:
    """The row's role; `KeyError` for a row the file does not classify."""
    return composition().roles[procedure_id].role


def rows_with(wanted: Role) -> list[str]:
    """Every row of the role, sorted."""
    return sorted(pid for pid, entry in composition().roles.items() if entry.role == wanted)


def pair_share(a: str, b: str, level: Level) -> float | None:
    """The recorded share of an excluded pair at `level`; `None` if the pair is allowed."""
    rows = (a, b) if a < b else (b, a)
    for pair in composition().excluded:
        if pair.rows == rows:
            return pair.shares.get(level)
    return None


def composable_pairs() -> list[tuple[str, str]]:
    """Every (frame, lexical) and lexical pair, each sorted, whatever the exclusions."""
    frames, lexicals = rows_with("frame"), rows_with("lexical")
    pairs = [(f, x) if f < x else (x, f) for f in frames for x in lexicals]
    pairs += list(combinations(lexicals, 2))
    return sorted(pairs)


def allowed_shape(procedure_ids: Sequence[str], level: Level) -> bool:
    """Whether these rows may compose at `level`: at least two, distinct, none solo, at most
    one frame, and no pair among them excluded at the level."""
    if len(procedure_ids) < 2 or len(set(procedure_ids)) != len(procedure_ids):
        return False
    roles = [role(pid) for pid in procedure_ids]
    if "solo" in roles or roles.count("frame") > 1:
        return False
    return all(pair_share(a, b, level) is None for a, b in combinations(procedure_ids, 2))


def allowed_shapes(k: int, level: Level) -> list[tuple[str, ...]]:
    """Every allowed set of k rows at `level`, each sorted, in sorted order."""
    return list(_allowed_shapes(k, level))


@cache
def _allowed_shapes(k: int, level: Level) -> tuple[tuple[str, ...], ...]:
    composable = rows_with("frame") + rows_with("lexical")
    return tuple(s for s in combinations(sorted(composable), k) if allowed_shape(s, level))


# --- vocabulary -----------------------------------------------------------------------------


def _key(instance: Instance) -> tuple[str, Lang, str]:
    return instance.procedure_id, instance.lang, json.dumps(instance.params, sort_keys=True)


@cache
def _admissible(procedure_id: str, lang: Lang, params_json: str) -> frozenset[str]:
    words = lexicon(lang)
    # One line per word; a word's offsets are [starts[i], starts[i] + len(word)).
    starts = [0]
    for word in words[:-1]:
        starts.append(starts[-1] + len(word) + 1)
    report = check(procedure_id, "\n".join(words), lang=lang, **json.loads(params_json))
    if not report.satisfied and not report.violations:
        raise ValueError(f"{procedure_id}: unsatisfied with no violation: not word-local")
    rejected: set[int] = set()
    for violation in report.violations:
        if violation.offset is None:
            raise ValueError(f"{procedure_id}: {violation.rule} has no offset: not word-local")
        rejected.add(bisect_right(starts, violation.offset) - 1)
    return frozenset(w for i, w in enumerate(words) if i not in rejected)


def admissible(instance: Instance) -> frozenset[str]:
    """The everyday words (`mint.lexicon`) a lexical component's checker passes alone.

    Read from one check of the whole lexicon, a word per line, by the offsets of the
    violations: for a word-local checker that is the verdict on each word alone, which
    `tests/test_composition.py` confirms word by word for every lexical row at several draws
    per level. A violation without an offset cannot be attributed, so it is refused, and so is
    a draw that leaves an `inferred_params` parameter unset: the checker would infer it from the
    whole lexicon (the commonest initial, vowel or ending), not judge each word alone.
    """
    if role(instance.procedure_id) != "lexical":
        raise ValueError(f"{instance.procedure_id} is not a lexical row")
    parsed = get(instance.procedure_id).parse_params(dict(instance.params))
    unset = [
        name for name in inferred_params(instance.procedure_id) if getattr(parsed, name) is None
    ]
    if unset:
        raise ValueError(
            f"{instance.procedure_id}: {unset} unset, so the checker would infer them from the "
            "whole text, not judge each word alone"
        )
    return _admissible(*_key(instance))


def inferred_params(procedure_id: str) -> tuple[str, ...]:
    """The row's parameters whose published role is `inferred` (`x-denckring-role` in
    `describe(...).params`): unset, the checker reads them off the text (`tautogram.initial`,
    `univocalic.vowel`, ...), so the verdict is not word by word. A `None` default alone says
    nothing: `anaphora.minimum` defaults to `None` and means every unit."""
    return tuple(sorted(n for n, role in param_roles(procedure_id).items() if role == "inferred"))


def _lexicals(components: Sequence[Instance]) -> list[Instance]:
    return [c for c in components if role(c.procedure_id) == "lexical"]


@cache
def _order(lang: Lang) -> dict[str, int]:
    return {w: i for i, w in enumerate(lexicon(lang))}


def _shared(components: Sequence[Instance]) -> frozenset[str]:
    sets = [admissible(c) for c in _lexicals(components)]
    if not sets:
        return frozenset(lexicon(components[0].lang))
    return frozenset.intersection(*sets)


def shared_vocabulary(components: Sequence[Instance]) -> tuple[str, ...]:
    """The everyday words every lexical component admits, in lexicon order (all of the
    lexicon if none is lexical: a frame admits every word)."""
    if not components:
        raise ValueError("no components")
    lexicals = _lexicals(components)
    return _vocabulary(components[0].lang, tuple(sorted(_key(c) for c in lexicals)))


@cache
def _vocabulary(lang: Lang, keys: tuple[tuple[str, Lang, str], ...]) -> tuple[str, ...]:
    sets = [_admissible(*key) for key in keys]
    common = frozenset.intersection(*sets) if sets else frozenset(lexicon(lang))
    return tuple(sorted(common, key=_order(lang).__getitem__))


def removed_share(component: Instance, others: Sequence[Instance]) -> float:
    """The share of the words `others` admit that the lexical `component` rejects; 0 when the
    others admit none."""
    if not others:
        raise ValueError("no other components")
    theirs = _shared(others)
    if not theirs:
        return 0.0
    return len(theirs - admissible(component)) / len(theirs)


def redundant(components: Sequence[Instance]) -> list[Instance]:
    """The lexical components that remove under `REDUNDANCY_SHARE` of the everyday words the
    other components admit (spec D8); a draw with any is redrawn."""
    out = []
    for i, component in enumerate(components):
        if role(component.procedure_id) != "lexical":
            continue
        others = [*components[:i], *components[i + 1 :]]
        if removed_share(component, others) < REDUNDANCY_SHARE:
            out.append(component)
    return out


# --- the witness ----------------------------------------------------------------------------


class Redundant(NoWitness):
    """A lexical component removes under `REDUNDANCY_SHARE` of the words the others admit."""


class TooFewWords(NoWitness):
    """The lexical components share fewer than `MIN_USABLE_WORDS` everyday words."""


def composite_floor(components: Sequence[Instance]) -> int | None:
    """The composite's word floor: the components' common floor when every one carries one
    (each is an open row above easy), else none (spec D8: a floor only when every component is
    open)."""
    floors = [c.word_floor for c in components]
    if None in floors:
        return None
    if len(set(floors)) != 1:
        raise ValueError(f"components minted at different floors: {floors}")
    return floors[0]


def _check_shape(components: Sequence[Instance], lang: Lang) -> None:
    """`ValueError` unless the components are a composite: at least two, distinct rows, one
    language and level, none solo, at most one frame (so at least one lexical)."""
    if len(components) < 2:
        raise ValueError(f"a composite needs at least two components, got {len(components)}")
    if any(c.lang != lang for c in components) or len({c.level for c in components}) != 1:
        raise ValueError("components must share the language and the level")
    pids = [c.procedure_id for c in components]
    roles = [role(pid) for pid in pids]
    if len(set(pids)) != len(pids) or "solo" in roles or roles.count("frame") > 1:
        raise ValueError(f"not a composite shape: {list(zip(pids, roles, strict=True))}")


def _prose(vocab: Sequence[str], count: int) -> str:
    return " ".join(islice(cycle(vocab), count)) + "."


def construct(components: Sequence[Instance], vocab: Sequence[str], count: int) -> str:
    """The components' frame construction (`witnesses.FRAMES`) from `vocab` to `count` words,
    or with no frame those words as prose; unchecked (`composite_witness` checks it), and
    `NoWitness` when the frame finds no material in `vocab`."""
    frames = [c for c in components if role(c.procedure_id) == "frame"]
    if frames:
        return FRAMES[frames[0].procedure_id](frames[0], vocab, count)
    return _prose(vocab, count)


def composite_witness(components: Sequence[Instance], lang: Lang) -> str:
    """A text meeting every component's checker and the composite floor, or `NoWitness`.

    The lexical components' shared vocabulary must hold at least `MIN_USABLE_WORDS` everyday
    words; it is handed to the frame's construction or, with no frame, joined as prose, to the
    floor (`composite_floor`) or `witnesses.DEFAULT_WORDS`. Redundancy is not judged here
    (`redundant`, `compose`). `ValueError` for components that are no composite shape.
    """
    _check_shape(components, lang)
    vocab = shared_vocabulary(components)
    if len(vocab) < MIN_USABLE_WORDS:
        raise TooFewWords(f"{len(vocab)} shared everyday words, {MIN_USABLE_WORDS} needed")
    floor = composite_floor(components)
    text = construct(components, vocab, floor or DEFAULT_WORDS)
    for component in components:
        report = check(component.procedure_id, text, lang=lang, **component.params)
        if not report.satisfied:
            rules = sorted({v.rule for v in report.violations})
            raise NoWitness(f"{component.procedure_id} rejects the construction: {rules}")
    if floor is not None and count_words(text, lang) < floor:
        raise NoWitness(f"the construction is under the floor of {floor}")
    return text


#: How many draws of a frame's parameters `condition_frame` tries, the given one included.
FRAME_ATTEMPTS = 20


class NoFrameDraw(NoWitness):
    """No draw of the frame's parameters in `FRAME_ATTEMPTS` has a witness beside the lexical
    components."""


def condition_frame(frame: Instance, lexical: Sequence[Instance]) -> Instance:
    """The frame with parameters the lexical components leave room for (ruling R63).

    The given frame is tried first; then its placeholders are redrawn with the frame row's own
    samplers at its level (`mint.draw_params`) from a generator seeded with the frame's and
    the lexical components' keys, so the result depends only on the inputs. The first draw
    whose composite has a witness is returned, keeping the frame's seed, level and floor; after
    `FRAME_ATTEMPTS` draws, `NoFrameDraw`. Raises `NoWitness` at once when the lexical
    components share too few words, which no frame draw can mend.
    """
    if role(frame.procedure_id) != "frame":
        raise ValueError(f"{frame.procedure_id} is not a frame row")
    lang = frame.lang
    key = "|".join(":".join(_key(c)) for c in [frame, *lexical])
    rng = random.Random(f"compose:{frame.level}:{key}")
    candidate = frame
    for attempt in range(FRAME_ATTEMPTS):
        if attempt:
            params = draw_params(frame.procedure_id, lang, rng, frame.level)
            candidate = frame.model_copy(update={"params": params})
        try:
            composite_witness([candidate, *lexical], lang)
        except TooFewWords:
            raise
        except NoWitness:
            continue
        return candidate
    raise NoFrameDraw(f"{frame.procedure_id}: no witness in {FRAME_ATTEMPTS} draws")


def compose(components: Sequence[Instance]) -> tuple[tuple[Instance, ...], str]:
    """The composite these components make, and its witness, or `NoWitness`.

    `Redundant` when a lexical component removes too little (spec D8); otherwise the frame, if
    any, is conditioned on the lexical components (`condition_frame`) and the witness built.
    The components come back in the given order, the frame's parameters perhaps redrawn.
    `ValueError` for components that are no composite shape. Deterministic in the inputs.
    """
    if len(components) < 2:
        raise ValueError(f"a composite needs at least two components, got {len(components)}")
    _check_shape(components, components[0].lang)
    # Memoised on every field of every component, so a caller always gets its own instances
    # back: the same draw recurs across pairs.
    keys = tuple(c.model_dump_json() for c in components)
    if keys not in _COMPOSED:
        if len(_COMPOSED) >= _MEMO_SIZE:
            _COMPOSED.clear()
        try:
            _COMPOSED[keys] = _compose([c.model_copy(deep=True) for c in components])
        except NoWitness as error:
            _COMPOSED[keys] = error
    found = _COMPOSED[keys]
    if isinstance(found, NoWitness):
        raise found
    # Copies each time, so no caller shares a `params` dict with the memo or another caller.
    components_found, text = found
    return tuple(c.model_copy(deep=True) for c in components_found), text


_Composed = tuple[tuple[Instance, ...], str]
_COMPOSED: dict[tuple[str, ...], "_Composed | NoWitness"] = {}
_MEMO_SIZE = 100_000


def _compose(components: Sequence[Instance]) -> _Composed:
    if found := redundant(components):
        names = [c.procedure_id for c in found]
        raise Redundant(f"{names} remove under {REDUNDANCY_SHARE:.0%} of the others' words")
    frames = [c for c in components if role(c.procedure_id) == "frame"]
    if frames:
        lexical = [c for c in components if role(c.procedure_id) == "lexical"]
        chosen = condition_frame(frames[0], lexical)
        components = [chosen if c is frames[0] else c for c in components]
    return tuple(components), composite_witness(components, components[0].lang)


# --- composite instances (K2, ruling R67) ---------------------------------------------------

#: How many draws `mint_composite` makes before it gives up (spec D8).
MAX_COMPOSITE_ATTEMPTS = 100

#: The composite sizes a run may ask for (`--compose`); 1 is the single-row benchmark.
COMPOSE_SIZES = (2, 3)

#: The version of the composite draw: what `mint_composite`, `compose`, `condition_frame` and the
#: frame constructions (`witnesses.FRAMES`) make of a seed. `tests/data/composite-snapshot.json`
#: records composites drawn at it; a change to what is drawn fails the gate until this is bumped
#: and the snapshot rewritten, and `composition_version` moves with it (final review I1).
COMPOSITE_DRAW_VERSION = "1"


class Composite(BaseModel):
    """One composite task: a single text must meet every component at once (spec D8).

    Each component is an ordinary minted `Instance` at the composite's level, all from one
    draw seed (`mint_composite`); a frame's parameters may have been redrawn by
    `condition_frame`, so a frame component is not always `mint(row, lang, seed, level)`.
    `seed` is the composite's own (`run.composite_seed`), `attempts` the draws it took
    (1 when the first composed), `word_floor` the composite floor (`composite_floor`).
    """

    model_config = ConfigDict(frozen=True)

    #: In shape order (the row ids sorted), which is also the prompt's numbering.
    components: tuple[Instance, ...]
    lang: Lang
    level: Level
    seed: int
    word_floor: int | None
    attempts: int

    @model_validator(mode="after")
    def _consistent(self) -> "Composite":
        pids = [c.procedure_id for c in self.components]
        if len(pids) < 2 or len(set(pids)) != len(pids):
            raise ValueError(f"a composite is at least two distinct rows, not {pids}")
        for part in self.components:
            if (part.lang, part.level, part.origin) != (self.lang, self.level, "minted"):
                raise ValueError(f"{part.procedure_id}: not minted in {self.lang} at {self.level}")
        if self.word_floor != composite_floor(self.components):
            raise ValueError(f"word_floor {self.word_floor} is not the components' floor")
        if self.attempts < 1:
            raise ValueError(f"attempts must be at least 1, got {self.attempts}")
        return self

    @property
    def k(self) -> int:
        return len(self.components)

    @property
    def procedure_ids(self) -> tuple[str, ...]:
        return tuple(c.procedure_id for c in self.components)

    @property
    def name(self) -> str:
        """The row ids joined by `+`, for messages and summaries."""
        return "+".join(self.procedure_ids)


#: What a run plans and records: a single-row instance or a composite.
Task = Instance | Composite


class NoComposite(RuntimeError):
    """No allowed shape, or no draw in `MAX_COMPOSITE_ATTEMPTS`, yields a composite."""


def _shapes(k: int, level: Level, rows: Collection[str] | None) -> list[tuple[str, ...]]:
    if k not in COMPOSE_SIZES:
        raise ValueError(f"a composite has {' or '.join(map(str, COMPOSE_SIZES))} rows, not {k}")
    shapes = allowed_shapes(k, level)
    if rows is not None:
        shapes = [s for s in shapes if set(s) <= set(rows)]
    return shapes


def eligible_rows(k: int, level: Level, rows: Collection[str] | None = None) -> list[str]:
    """The rows of some allowed shape of `k` rows at `level` (within `rows`, when given),
    sorted: those a composite may lead with (ruling R68)."""
    return sorted({pid for shape in _shapes(k, level, rows) for pid in shape})


def _generator(k: int, lang: Lang, seed: int, level: Level) -> random.Random:
    # A string seed is hashed with SHA-512, so it is stable across processes.
    return random.Random(f"composite:{seed}:{k}:{lang}:{level}")


def first_row(
    k: int, lang: Lang, seed: int, level: Level = "easy", *, rows: Collection[str] | None = None
) -> str:
    """The row the composite of `seed` leads with: the generator's first draw, uniform over
    `eligible_rows` (ruling R68); `NoComposite` when no shape is allowed."""
    return _lead(_generator(k, lang, seed, level), _shapes(k, level, rows), k, level)


def _lead(rng: random.Random, shapes: Sequence[tuple[str, ...]], k: int, level: Level) -> str:
    """The generator's first draw: a row uniform over the rows of `shapes` (ruling R68)."""
    eligible = sorted({pid for shape in shapes for pid in shape})
    if not eligible:
        raise NoComposite(f"no allowed shape of {k} rows at {level} among the given rows")
    return rng.choice(eligible)


def mint_composite(
    k: int, lang: Lang, seed: int, level: Level = "easy", *, rows: Collection[str] | None = None
) -> Composite:
    """A composite of `k` rows drawn from `seed` at `level` (spec D8, rulings R68, R69).

    One generator, seeded with `"composite:{seed}:{k}:{lang}:{level}"`, makes every draw. It
    first draws the row the composite leads with, uniformly among `eligible_rows` (the rows of
    some allowed shape, within `rows` when given: `first_row`), so every eligible row leads
    equally often whatever the number of shapes it is in. Each draw then takes a shape uniformly
    among the allowed shapes holding that row and one draw seed `s`, and each component is
    `mint(row, lang, s, level)`. Sharing `s` does not correlate the components: each row's
    generator is keyed by its own id (`mint.rng_key`). `compose` then refuses a redundant
    draw, conditions the frame and builds the witness. A draw it refuses (`NoWitness`) keeps
    the first row and redraws the shape and the seed (R69), so a row whose composites often fail
    is not drawn less often. The draws taken are recorded as `attempts`; after
    `MAX_COMPOSITE_ATTEMPTS`, `NoComposite`, never a skip. Shape frequencies are not uniform.
    """
    shapes = _shapes(k, level, rows)
    rng = _generator(k, lang, seed, level)
    lead = _lead(rng, shapes, k, level)
    holding = [shape for shape in shapes if lead in shape]
    for attempt in range(1, MAX_COMPOSITE_ATTEMPTS + 1):
        shape = rng.choice(holding)
        draw_seed = rng.getrandbits(63)
        drawn = [mint(pid, lang, draw_seed, level) for pid in shape]
        try:
            components, _ = compose(drawn)
        except NoWitness:
            continue
        return Composite(
            components=components,
            lang=lang,
            level=level,
            seed=seed,
            word_floor=composite_floor(components),
            attempts=attempt,
        )
    raise NoComposite(
        f"no composite of {k} rows at {level} leading with {lead} from seed {seed} in "
        f"{MAX_COMPOSITE_ATTEMPTS} draws"
    )


# --- measuring and recording exclusions (spec D8) ------------------------------------------

#: Seeds a pair's share is measured over at each level.
PAIR_SEEDS = range(60)

Cause = Literal["redundant", "few", "frame", "witness"]

#: The recorded reason for an excluded pair, by the commonest cause of its failed draws.
CAUSES: dict[Cause, str] = {
    "redundant": "Mostly redundant: a component removes under a tenth of the words the others "
    "admit (a frame admits every word).",
    "few": f"Mostly fewer than {MIN_USABLE_WORDS} everyday words meet the lexical rows.",
    "frame": f"Mostly no draw of the frame in {FRAME_ATTEMPTS} has a witness among the shared "
    "words.",
    "witness": "Mostly a component rejects the construction from the shared words.",
}


#: Each row's draw recurs across the pairs it is measured in.
_minted = cache(mint)


def outcome(
    procedure_ids: Sequence[str], seed: int, level: Level, lang: Lang = "en"
) -> Cause | None:
    """Why the draw of these rows at `seed` and `level` yields no composite; `None` if it does."""
    try:
        compose([_minted(pid, lang, seed, level) for pid in procedure_ids])
    except Redundant:
        return "redundant"
    except NoFrameDraw:
        return "frame"
    except TooFewWords:
        return "few"
    except NoWitness:
        return "witness"
    return None


def measure(procedure_ids: Sequence[str], level: Level) -> tuple[float, str | None]:
    """The share of `PAIR_SEEDS` yielding a composite, and the reason recorded if the rows are
    excluded (the commonest cause of failure, ties in `CAUSES` order)."""
    causes = [outcome(procedure_ids, seed, level) for seed in PAIR_SEEDS]
    failed = [c for c in causes if c is not None]
    share = 1 - len(failed) / len(causes)
    if not failed:
        return share, None
    order = list(CAUSES)
    commonest = max(order, key=lambda c: (failed.count(c), -order.index(c)))
    return share, CAUSES[commonest]


#: The line in `data/composition.toml` after which the exclusions are generated.
EXCLUSIONS_MARKER = "# --- excluded pairs (generated: python -m denckring_bench.composition) ---"


def render_exclusions() -> str:
    """The `[[excluded]]` entries as measured now: a pair is listed with each level where its
    share is under `MIN_PAIR_SHARE`, and the reason of the first such level."""
    blocks = []
    for pair in composable_pairs():
        shares: dict[Level, float] = {}
        reasons: list[str] = []
        for level in LEVELS:
            share, reason = measure(pair, level)
            if share < MIN_PAIR_SHARE:
                shares[level] = round(share, 2)
                reasons.append(str(reason))
        if shares:
            listed = ", ".join(f"{lv} = {sh}" for lv, sh in shares.items())
            rows = ", ".join(f'"{r}"' for r in pair)
            blocks.append(
                f'[[excluded]]\nrows = [{rows}]\nshares = {{ {listed} }}\nreason = "{reasons[0]}"\n'
            )
    return "\n".join(blocks)


def _main() -> None:  # pragma: no cover - a maintenance command, run by hand
    """Rewrite the generated part of the packaged `data/composition.toml` (an editable install's
    source file) from a fresh measurement."""
    path = Path(str(data_dir().joinpath("composition.toml")))
    text = path.read_text(encoding="utf-8")
    head = text[: text.index(EXCLUSIONS_MARKER) + len(EXCLUSIONS_MARKER)]
    path.write_text(f"{head}\n\n{render_exclusions()}", encoding="utf-8", newline="\n")


if __name__ == "__main__":  # pragma: no cover
    _main()
