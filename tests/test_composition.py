"""Composition (spec D8; plan 2026-10-01-headroom, Task K1): roles, word-locality, redundancy,
the composite witness and the pair table, each held to evidence."""

import hashlib
import random
from collections.abc import Sequence
from functools import cache

import pytest
from denckring import check

from denckring_bench import composition as composition_module
from denckring_bench.composition import (
    MIN_PAIR_SHARE,
    REDUNDANCY_SHARE,
    admissible,
    allowed_shape,
    allowed_shapes,
    composable_pairs,
    composite_floor,
    composite_witness,
    composition,
    composition_version,
    pair_share,
    parse_composition,
    redundant,
    removed_share,
    role,
    rows_with,
    shared_vocabulary,
    usable,
)
from denckring_bench.levels import LEVELS, Level, count_words
from denckring_bench.mint import MIN_USABLE_WORDS, Instance, lexicon, mint, mintable_pool
from denckring_bench.templates import MalformedTemplateFile
from denckring_bench.witnesses import FRAMES, NoWitness

#: Seeds each pair's witness share is measured over, at every level (spec D8).
PAIR_SEEDS = range(60)

#: Draws per level at which each lexical row's word-locality is checked word by word.
LOCALITY_SEEDS = range(3)

minted = cache(mint)


def _pool_ids() -> list[str]:
    rows, _ = mintable_pool("en")
    return [r.procedure_id for r in rows]


def _instance(
    pid: str, level: Level = "hard", floor: int | None = None, **params: str | int
) -> Instance:
    return Instance(
        procedure_id=pid,
        lang="en",
        params=params,
        seed=0,
        origin="minted",
        level=level,
        word_floor=floor,
    )


# --- the composition file -------------------------------------------------------------------


def test_every_pool_row_has_a_role_and_no_entry_is_stale() -> None:
    assert set(composition().roles) == set(_pool_ids())


def test_every_role_occurs_and_the_frames_are_the_frame_constructions() -> None:
    assert {entry.role for entry in composition().roles.values()} == {"lexical", "frame", "solo"}
    assert set(rows_with("frame")) == set(FRAMES)


def test_the_composition_version_is_the_file_hash() -> None:
    text = composition_module._composition_file()
    assert composition_version() == hashlib.sha256(text.encode()).hexdigest()
    assert len(composition_version()) == 64


_ROWS = '[rows.lipogram]\nrole = "lexical"\nreason = "r"\n[rows.acrostic]\nrole = "frame"\n'
_ROWS += 'reason = "r"\n[rows.pangram]\nrole = "solo"\nreason = "r"\n'


@pytest.mark.parametrize(
    "text",
    [
        "[other]\n",
        '[rows.lipogram]\nrole = "both"\nreason = "r"\n',
        '[rows.lipogram]\nrole = "lexical"\nreason = """two\nlines"""\n',
        '[rows.lipogram]\nrole = "lexical"\nreason = "r"\nextra = 1\n',
        _ROWS
        + '[[excluded]]\nrows = ["lipogram", "acrostic"]\nshares = {hard = 0.1}\nreason = "r"\n',
        _ROWS
        + '[[excluded]]\nrows = ["acrostic", "lipogram"]\nshares = {hard = 0.5}\nreason = "r"\n',
        _ROWS + '[[excluded]]\nrows = ["acrostic", "lipogram"]\nshares = {}\nreason = "r"\n',
        _ROWS
        + '[[excluded]]\nrows = ["lipogram", "pangram"]\nshares = {hard = 0.1}\nreason = "r"\n',
        _ROWS
        + '[[excluded]]\nrows = ["acrostic", "lipogram"]\nshares = {hard = 0.1}\nreason = "r"\n'
        '[[excluded]]\nrows = ["acrostic", "lipogram"]\nshares = {easy = 0.1}\nreason = "r"\n',
    ],
)
def test_a_malformed_composition_file_is_refused(text: str) -> None:
    with pytest.raises(MalformedTemplateFile):
        parse_composition(text, "test")


def test_a_well_formed_composition_file_parses() -> None:
    text = _ROWS + '[[excluded]]\nrows = ["acrostic", "lipogram"]\nshares = {hard = 0.1}\n'
    parsed = parse_composition(text + 'reason = "r"\n', "test")
    assert parsed.excluded[0].shares == {"hard": 0.1}


# --- word-locality (D8: what makes a row lexical) -------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("pid", rows_with("lexical"))
def test_lexical_rows_are_word_local(pid: str, level: Level) -> None:
    """The checker passes each admissible everyday word alone, rejects every other word alone,
    and passes all the admissible words joined."""
    for seed in LOCALITY_SEEDS:
        instance = mint(pid, "en", seed, level)
        words = admissible(instance)
        alone = {w for w in lexicon("en") if check(pid, w, lang="en", **instance.params).satisfied}
        assert words == alone, (instance.params, sorted(words ^ alone)[:5])
        assert words, f"{instance.params}: no everyday word passes alone"
        joined = check(pid, " ".join(sorted(words)), lang="en", **instance.params)
        assert joined.satisfied, (instance.params, joined.violations[:3])


def test_admissible_refuses_a_row_that_is_not_lexical() -> None:
    with pytest.raises(ValueError, match="not a lexical row"):
        admissible(mint("acrostic", "en", 0))


# --- redundancy -----------------------------------------------------------------------------


def test_a_component_that_removes_nothing_new_is_redundant() -> None:
    """Spec D8's example: forbidding `a` beside a univocalic in `e` removes no word."""
    univocalic = _instance("univocalic", vowel="e")
    lipogram = _instance("lipogram", forbidden="a")
    assert removed_share(lipogram, [univocalic]) == 0
    assert redundant([univocalic, lipogram]) == [lipogram]


def test_components_that_each_remove_a_tenth_are_not_redundant() -> None:
    lipogram = _instance("lipogram", forbidden="e")
    tautogram = _instance("tautogram", initial="s")
    assert removed_share(lipogram, [tautogram]) >= REDUNDANCY_SHARE
    assert removed_share(tautogram, [lipogram]) >= REDUNDANCY_SHARE
    assert redundant([lipogram, tautogram]) == []


def test_beside_a_frame_alone_a_lexical_component_must_remove_a_tenth_of_the_lexicon() -> None:
    frame = _instance("single_sentence")
    rare = _instance("lipogram", forbidden="z")
    common = _instance("lipogram", forbidden="e")
    assert sum("z" in w for w in lexicon("en")) < REDUNDANCY_SHARE * len(lexicon("en"))
    assert redundant([frame, rare]) == [rare]
    assert redundant([frame, common]) == []


def test_the_shared_vocabulary_is_what_every_lexical_component_admits_in_lexicon_order() -> None:
    components = [_instance("lipogram", forbidden="e"), _instance("univocalic", vowel="a")]
    vocab = shared_vocabulary([*components, _instance("single_sentence")])
    assert list(vocab) == [
        w for w in lexicon("en") if "e" not in w and w in admissible(components[1])
    ]
    assert len(vocab) >= MIN_USABLE_WORDS


# --- the composite witness ------------------------------------------------------------------


def _meets(text: str, components: Sequence[Instance]) -> None:
    for c in components:
        report = check(c.procedure_id, text, lang="en", **c.params)
        assert report.satisfied, (c.procedure_id, report.violations[:3])


@pytest.mark.parametrize(
    "components",
    [
        [
            _instance("lipogram", floor=300, forbidden="e"),
            _instance("tautogram", floor=300, initial="s"),
        ],
        [
            _instance("sentence_length_constraint", floor=300, words=15),
            _instance("univocalic", floor=300, vowel="o"),
            _instance("consonantal_lipogram", floor=300, forbidden="nrst"),
        ],
        [_instance("acrostic", target="moon", unit="line"), _instance("lipogram", forbidden="e")],
        [
            _instance("anaphora", floor=300, opening="shall", unit="clause"),
            _instance("bivocalic", floor=300, vowels="ai"),
        ],
    ],
    ids=["lexical-pair", "frame-and-two", "shaped-frame", "anaphora"],
)
def test_a_composite_witness_meets_every_component_and_the_floor(
    components: list[Instance],
) -> None:
    text = composite_witness(components, "en")
    _meets(text, components)
    floor = composite_floor(components)
    assert floor is None or count_words(text, "en") >= floor


def test_the_floor_applies_only_when_every_component_carries_one() -> None:
    open_ = _instance("lipogram", floor=300, forbidden="e")
    assert composite_floor([open_, _instance("tautogram", floor=300, initial="s")]) == 300
    assert composite_floor([open_, _instance("acrostic", target="moon", unit="line")]) is None
    with pytest.raises(ValueError, match="different floors"):
        composite_floor([open_, _instance("tautogram", "medium", floor=100, initial="s")])


def test_no_witness_when_the_shared_vocabulary_is_too_small() -> None:
    components = [_instance("tautogram", initial="x"), _instance("univocalic", vowel="u")]
    assert len(shared_vocabulary(components)) < MIN_USABLE_WORDS
    with pytest.raises(NoWitness, match="shared everyday words"):
        composite_witness(components, "en")


def test_no_witness_when_the_frame_contradicts_a_lexical_component() -> None:
    lipogram = _instance("lipogram", forbidden="e")
    with pytest.raises(NoWitness):
        composite_witness([_instance("acrostic", target="eel", unit="line"), lipogram], "en")
    with pytest.raises(NoWitness, match="lipogram rejects"):
        composite_witness([_instance("anaphora", opening="tree", unit="line"), lipogram], "en")


@pytest.mark.parametrize(
    "pids",
    [
        ["lipogram", "pangram"],
        ["acrostic", "anaphora", "lipogram"],
        ["lipogram", "lipogram"],
        ["acrostic"],
    ],
)
def test_a_composite_shape_is_distinct_rows_at_most_one_frame_and_no_solo(pids: list[str]) -> None:
    components = [mint(pid, "en", 0, "hard") for pid in pids]
    assert not allowed_shape(pids, "hard")
    with pytest.raises(ValueError):
        composite_witness(components, "en")


def test_an_excluded_pair_is_no_allowed_shape_at_its_levels() -> None:
    pair = composition().excluded[0]
    for level in LEVELS:
        assert allowed_shape(pair.rows, level) == (level not in pair.shares)
    assert all(not set(pair.rows) <= set(s) for s in allowed_shapes(3, next(iter(pair.shares))))


# --- the pair table (spec D8: every allowed shape yields a witness for most seeds) ----------


@cache
def _share(pids: tuple[str, ...], level: Level) -> float:
    """The share of `PAIR_SEEDS` whose draw of these rows at `level` yields a composite."""
    hits = sum(usable([minted(p, "en", s, level) for p in pids], "en") for s in PAIR_SEEDS)
    return hits / len(PAIR_SEEDS)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("pair", composable_pairs(), ids="+".join)
def test_a_pair_under_half_is_excluded_with_its_share_and_no_exclusion_is_stale(
    pair: tuple[str, str], level: Level
) -> None:
    measured = _share(pair, level)
    recorded = pair_share(*pair, level)
    if measured < MIN_PAIR_SHARE:
        assert recorded == round(measured, 2), f"exclude {pair} at {level}: share {measured:.2f}"
    else:
        assert recorded is None, f"stale: {pair} yields {measured:.2f} at {level}"


@pytest.mark.parametrize("level", LEVELS)
def test_most_three_row_draws_yield_a_composite(level: Level) -> None:
    """k = 3: a shape drawn uniformly from the allowed ones, per seed; at least half yield a
    composite (the share is in the K1 report)."""
    shapes = allowed_shapes(3, level)
    assert shapes
    hits = 0
    for seed in PAIR_SEEDS:
        shape = random.Random(f"compose:3:{seed}:{level}").choice(shapes)
        hits += usable([minted(p, "en", seed, level) for p in shape], "en")
    assert hits / len(PAIR_SEEDS) >= MIN_PAIR_SHARE, hits


def test_every_exclusion_names_a_composable_pair() -> None:
    pairs = set(composable_pairs())
    for pair in composition().excluded:
        assert pair.rows in pairs, pair.rows
        assert role(pair.rows[0]) != "solo" and role(pair.rows[1]) != "solo"
