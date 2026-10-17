"""Difficulty levels: the word floor, row shapes and per-level satisfiability (spec D2, D4, D5).

A run is at one level, `easy`, `medium` or `hard` (default `easy`). Easy is the benchmark as it
was before levels existed, byte for byte: the same instances for a seed and the same prompts.
Medium and hard change two things:

- **A word floor for open rows.** Every pool row is classified in `data/levels.toml` as `open`
  (the model chooses the length: free prose or verse with no count its parameters fix) or
  `shaped` (the length is fixed or bounded by the form or the parameters: a sestina, a square,
  one line per letter of a target). An open row gets a floor of `WORD_FLOORS[level]` words,
  stated by the prompt wrapper; a shaped row never gets one.
- **Harder draws**, per `(procedure_id, param)` in `mint`.

Words are counted with the language pack's own segmentation (`LanguagePack.tokenize`, a public
protocol method): a word is a run of letters, with internal apostrophes; digits, punctuation and
symbols are not words, and a hyphen or a full stop splits (`x-ray` and `e.g.` are two words
each). The count is of the extracted text, so a fence and any commentary around it never count.

A missed floor fails the instance whatever the checker said: the record keeps the checker's
`Report` untouched and adds a `LengthVerdict`; the bench's own violation for it is
`below_word_floor` (ruling R46), and the instance scores `checker score * min(1, words/floor)`.

The lipogram length ladder (spec D11 §1) adds a ceiling: an answer above it fails as one below
the floor does, with the bench's violation `above_word_ceiling` (class `length`), and scores
`checker score * ceiling/words` (ruling R94). The turns suite (D11 §5) windows each turn and
control the same way (ruling R123); no level and no other suite has a ceiling.

Each row's medium and hard settings carry a satisfiability flag (D4): `proven` (a known text,
a golden case, passes), `construction` (a mechanical construction passes; `witnesses` builds
it), or `unproven`. A test checks either claim at every draw of a fixed sample of seeds per
level (`tests/test_levels.py`, `WITNESS_SEEDS`), under the checker's reading, as D4 says of a
constructed fixture: the word draws have too many values to enumerate.
"""

import hashlib
import tomllib
from functools import cache
from typing import Any, Literal, get_args

from denckring import Lang, get_pack
from pydantic import (
    BaseModel,
    ConfigDict,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from denckring_bench.templates import MalformedTemplateFile, data_dir

Level = Literal["easy", "medium", "hard"]
LEVELS: tuple[Level, ...] = get_args(Level)

#: The levels with a floor and harder draws; `easy` has neither.
HARDER_LEVELS: tuple[Level, ...] = ("medium", "hard")

#: The word floor of an `open` row at each level (plan, 2026-09-30); a shaped row has none.
WORD_FLOORS: dict[Level, int | None] = {"easy": None, "medium": 100, "hard": 300}

Shape = Literal["open", "shaped"]
Proof = Literal["proven", "construction", "unproven"]

#: The bench's own violation rule for a missed floor (ruling R46; class `length`).
BELOW_WORD_FLOOR = "below_word_floor"

#: The bench's own violation rule for an answer above its ceiling (spec D11 §1; class `length`).
ABOVE_WORD_CEILING = "above_word_ceiling"


class Satisfiability(BaseModel):
    """Why a row's setting at one level can be met (spec D4), in one line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    proof: Proof
    note: str


class RowLevels(BaseModel):
    """One pool row's entry in `data/levels.toml`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shape: Shape
    #: One line: why the row is open or shaped.
    reason: str
    medium: Satisfiability
    hard: Satisfiability

    def at(self, level: Level) -> Satisfiability | None:
        """The satisfiability note at `level`; `None` at easy, which D4's `by_proof` covers."""
        if level == "medium":
            return self.medium
        if level == "hard":
            return self.hard
        return None


def parse_levels(text: str, where: str) -> dict[str, RowLevels]:
    """A levels file's text as `procedure_id -> RowLevels`; only a `[rows.<id>]` table each."""
    data = tomllib.loads(text)
    if set(data) != {"rows"} or not isinstance(data["rows"], dict):
        raise MalformedTemplateFile(f"{where}: expected only [rows.<procedure_id>] tables")
    out: dict[str, RowLevels] = {}
    for pid, table in data["rows"].items():
        try:
            out[pid] = RowLevels.model_validate(table)
        except ValueError as error:
            raise MalformedTemplateFile(f"{where}: rows.{pid}: {error}") from error
        row = out[pid]
        for name, line in (
            ("reason", row.reason),
            ("medium.note", row.medium.note),
            ("hard.note", row.hard.note),
        ):
            if "\n" in line or not line.strip():
                raise MalformedTemplateFile(f"{where}: rows.{pid}.{name}: expected one line")
    return out


def _levels_file() -> str:
    return data_dir().joinpath("levels.toml").read_text(encoding="utf-8")


@cache
def row_levels() -> dict[str, RowLevels]:
    """Every classified row, by procedure id."""
    return parse_levels(_levels_file(), "levels.toml")


def levels_version() -> str:
    """The SHA-256 of `data/levels.toml`, recorded in the manifest: shapes and proof flags
    compare only across runs with the same file."""
    return hashlib.sha256(_levels_file().encode("utf-8")).hexdigest()


def shape(procedure_id: str) -> Shape:
    """The row's shape; `KeyError` for a row the file does not classify."""
    return row_levels()[procedure_id].shape


def word_floor(procedure_id: str, level: Level) -> int | None:
    """The floor an instance of the row gets at `level`: none at easy or for a shaped row.

    Easy never reads the levels file, so easy minting does not depend on it."""
    if level == "easy" or shape(procedure_id) == "shaped":
        return None
    return WORD_FLOORS[level]


def recorded_shape(procedure_id: str) -> Shape | None:
    """The row's shape for a run record; `None` for a row the file does not classify (a test
    holds every pool row classified)."""
    entry = row_levels().get(procedure_id)
    return None if entry is None else entry.shape


def level_proof(procedure_id: str, level: Level) -> Proof | None:
    """The row's satisfiability flag at `level`; `None` at easy, which never reads the file."""
    if level == "easy":
        return None
    note = row_levels()[procedure_id].at(level)
    return None if note is None else note.proof


#: The rows whose `levels.toml` claim at a level is not shown in a language (spec D18): at
#: `tests/test_levels.py`'s `WITNESS_SEEDS` the bench has no passing witness for them there (in
#: German the charade, snowball and reverse-snowball constructions and the pangrammatic window's
#: perfect pangram draw on words or golden cases German lacks). Such a row is excluded from that
#: language's pool at that level (`mintable_pool`), not reworded; a test holds the table to the
#: witnesses both ways. English has no entry: its pool and `levels.toml` are as they were (R188).
LEVEL_UNPROVEN: dict[Lang, dict[Level, frozenset[str]]] = {
    "de": {
        "medium": frozenset({"charade", "pangrammatic_window", "reverse_snowball", "snowball"}),
        "hard": frozenset({"charade", "pangrammatic_window", "reverse_snowball", "snowball"}),
    },
}


def level_unproven(procedure_id: str, level: Level, lang: Lang) -> bool:
    """Whether the row's `level` setting is not shown satisfiable in `lang` (`LEVEL_UNPROVEN`);
    never at easy, which makes no level claim."""
    return procedure_id in LEVEL_UNPROVEN.get(lang, {}).get(level, frozenset())


def level_unproven_reason(level: Level, lang: Lang) -> str:
    """The exclusion reason of a row `level_unproven` names."""
    return f"level_unproven: {level} setting not shown satisfiable in {lang}"


def count_words(text: str, lang: Lang) -> int:
    """The number of words in `text` by the pack's segmentation (see the module docstring)."""
    return len(get_pack(lang).tokenize(text))


class LengthVerdict(BaseModel):
    """The bench's own length verdict on one answer; only an instance with a floor has one."""

    model_config = ConfigDict(frozen=True)

    words: int
    floor: int
    met: bool
    #: The most words the answer may have: the top of a length-ladder lipogram's window (spec
    #: D11 §1) or a turn's or control's (§5). `None`, and omitted from the JSON, for every
    #: other floor.
    ceiling: int | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "LengthVerdict":
        if self.floor < 1 or self.words < 0:
            raise ValueError(f"floor must be at least 1 and words at least 0: {self!r}")
        if self.ceiling is not None and self.ceiling < self.floor:
            raise ValueError(f"a ceiling is at least the floor: {self!r}")
        if self.met != (self.words >= self.floor and not self.above):
            raise ValueError(f"met must say whether {self.words} words fit {self.window}")
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_ceiling(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("ceiling", 0) is None:
            data.pop("ceiling")
        return data

    @property
    def above(self) -> bool:
        """Whether the answer runs past its ceiling."""
        return self.ceiling is not None and self.words > self.ceiling

    @property
    def window(self) -> str:
        return f">= {self.floor}" if self.ceiling is None else f"[{self.floor}, {self.ceiling}]"

    @property
    def rule(self) -> str | None:
        """The bench's violation for a missed window: `below_word_floor` or
        `above_word_ceiling`; `None` when it is met."""
        if self.words < self.floor:
            return BELOW_WORD_FLOOR
        return ABOVE_WORD_CEILING if self.above else None

    @property
    def factor(self) -> float:
        """What the checker's score is multiplied by: `min(1, words / floor)`, and above a
        ceiling `ceiling / words`, the share of the answer the window holds (ruling R94)."""
        if self.above:
            assert self.ceiling is not None  # `above` says so
            return self.ceiling / self.words
        return min(1.0, self.words / self.floor)


def length_verdict(
    text: str, floor: int | None, lang: Lang, ceiling: int | None = None
) -> LengthVerdict | None:
    """`text` against `floor` and any `ceiling`; `None` when there is no floor."""
    if floor is None:
        if ceiling is not None:
            raise ValueError("a ceiling needs a floor")
        return None
    words = count_words(text, lang)
    met = words >= floor and (ceiling is None or words <= ceiling)
    return LengthVerdict(words=words, floor=floor, met=met, ceiling=ceiling)
