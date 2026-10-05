"""Composition (spec D8; plan 2026-10-01-headroom, Task K1): roles, word-locality, redundancy,
the composite witness and the pair table, each held to evidence."""

import hashlib
import json
import random
from collections.abc import Sequence
from functools import cache

import pytest
from denckring import check, get

from denckring_bench import composition as composition_module
from denckring_bench.composition import (
    FRAME_ATTEMPTS,
    MIN_PAIR_SHARE,
    PAIR_SEEDS,
    REDUNDANCY_SHARE,
    NoFrameDraw,
    Redundant,
    TooFewWords,
    admissible,
    allowed_shape,
    allowed_shapes,
    composable_pairs,
    compose,
    composite_floor,
    composite_witness,
    composition,
    composition_version,
    condition_frame,
    inferred_params,
    measure,
    pair_share,
    parse_composition,
    redundant,
    removed_share,
    role,
    rows_with,
    shared_vocabulary,
)
from denckring_bench.levels import LEVELS, Level, count_words
from denckring_bench.mint import MIN_USABLE_WORDS, Instance, lexicon, mint, mintable_pool
from denckring_bench.templates import MalformedTemplateFile
from denckring_bench.witnesses import FRAMES, NoWitness

#: Draws per level at which each lexical row's word-locality is checked word by word.
LOCALITY_SEEDS = range(3)


@cache
def _alone(pid: str, params_json: str) -> frozenset[str]:
    """The everyday words the row's checker passes one at a time."""
    procedure, params = get(pid), json.loads(params_json)
    return frozenset(w for w in lexicon("en") if procedure.check(w, lang="en", **params).satisfied)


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


def test_the_composition_version_hashes_the_file_and_the_drawing_constants() -> None:
    text = composition_module._composition_file()
    constants = json.dumps(composition_module.drawing_constants(), sort_keys=True)
    expected = hashlib.sha256(f"{text}\0{constants}".encode()).hexdigest()
    assert composition_version() == expected and len(expected) == 64


@pytest.mark.parametrize(
    "name",
    [
        "MAX_COMPOSITE_ATTEMPTS",
        "REDUNDANCY_SHARE",
        "MIN_USABLE_WORDS",
        "FRAME_ATTEMPTS",
        "MIN_PAIR_SHARE",
        "DEFAULT_WORDS",
        "COMPOSE_SIZES",
        "COMPOSITE_DRAW_VERSION",
    ],
)
def test_changing_a_drawing_constant_changes_the_composition_version(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = composition_version()
    value = getattr(composition_module, name)
    changed = (*value, 4) if isinstance(value, tuple) else value * 2
    monkeypatch.setattr(composition_module, name, changed)
    assert composition_version() != before


def test_the_composition_version_changes_with_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    before = composition_version()
    text = composition_module._composition_file()
    monkeypatch.setattr(composition_module, "_composition_file", lambda: text + "\n")
    assert composition_version() != before


_ROWS = (
    '[rows.lipogram]\nrole = "lexical"\nreason = "r"\n[rows.acrostic]\nrole = "frame"\n'
    'reason = "r"\n[rows.pangram]\nrole = "solo"\nreason = "r"\n'
)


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
    and passes all the admissible words joined, on one line and a word per line."""
    for seed in LOCALITY_SEEDS:
        instance = mint(pid, "en", seed, level)
        words = admissible(instance)
        alone = _alone(pid, json.dumps(instance.params, sort_keys=True))
        assert words == alone, (instance.params, sorted(words ^ alone)[:5])
        assert words, f"{instance.params}: no everyday word passes alone"
        for separator in (" ", "\n"):
            joined = check(pid, separator.join(sorted(words)), lang="en", **instance.params)
            assert joined.satisfied, (instance.params, repr(separator), joined.violations[:3])


def _word_local_at(instance: Instance) -> bool:
    """Whether the row passes the word-locality procedure at this draw: some everyday word
    passes alone, and those words joined, on one line and a word per line, pass too."""
    words = _alone(instance.procedure_id, json.dumps(instance.params, sort_keys=True))
    return bool(words) and all(
        check(
            instance.procedure_id, sep.join(sorted(words)), lang="en", **instance.params
        ).satisfied
        for sep in (" ", "\n")
    )


#: Solo rows that pass the word-locality procedure at every draw checked, each with why it is
#: still not composed: `fixed form` (one answer or square), `answer only` (a word, a phrase or a
#: list of words and nothing else), `one-line form` (one line, which contradicts a frame's lines or
#: a floor), `whole letter set` (must use every letter of a set somewhere), `one-word
#: removal` (removes one word, so never a tenth), `too few words` (under 20 real everyday words).
WORD_LOCAL_SOLO = {
    "charade": "one-line form",
    "letter_bank": "whole letter set",
    "liponym": "one-word removal",
    "monoconsonantal": "too few words",
    "sator_square": "fixed form",
    "semordnilap": "answer only",
    "word_square": "fixed form",
}


@pytest.mark.parametrize("pid", rows_with("solo"))
def test_a_solo_row_fails_word_locality_somewhere_or_says_why_not(pid: str) -> None:
    if pid in WORD_LOCAL_SOLO:
        return
    draws = (mint(pid, "en", seed, level) for level in LEVELS for seed in LOCALITY_SEEDS)
    assert not all(_word_local_at(d) for d in draws), (
        f"{pid} is word-local at every draw: classify it lexical or name it in WORD_LOCAL_SOLO"
    )


def test_the_word_local_solo_allowlist_is_solo_rows_only() -> None:
    assert set(WORD_LOCAL_SOLO) <= set(rows_with("solo"))


_INFERRED = [(pid, name) for pid in rows_with("lexical") for name in inferred_params(pid)]


def test_the_inferring_parameters_are_found_mechanically() -> None:
    assert {("tautogram", "initial"), ("univocalic", "vowel")} <= set(_INFERRED)


def test_an_inferring_parameter_is_one_whose_published_role_says_so() -> None:
    """Read from the schema's `x-denckring-role`, not from a `None` default: `anaphora.minimum`
    defaults to `None` too, but unset it means every unit (a leniency), not a value read off
    the text."""
    assert inferred_params("anaphora") == ("opening",)
    assert inferred_params("n_plus_7") == ()


@pytest.mark.parametrize(("pid", "param"), _INFERRED)
def test_admissible_refuses_a_draw_that_leaves_the_checker_to_infer(pid: str, param: str) -> None:
    """With the parameter unset the checker infers it from the whole text, so a check of the
    lexicon would not be each word's verdict alone (review M3)."""
    with pytest.raises(ValueError, match=f"{param}.*infer"):
        admissible(_instance(pid))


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
        ["lipogram"],
        [],
    ],
)
def test_a_composite_shape_is_two_or_more_distinct_rows_at_most_one_frame_and_no_solo(
    pids: list[str],
) -> None:
    components = [mint(pid, "en", 0, "hard") for pid in pids]
    assert not allowed_shape(pids, "hard")
    with pytest.raises(ValueError):
        composite_witness(components, "en")
    with pytest.raises(ValueError):
        compose(components)


def test_compose_returns_the_callers_own_instances_whatever_it_remembers() -> None:
    """The memo must not hand one caller another's seed (or any other field) back."""
    lipogram, tautogram = _instance("lipogram", forbidden="e"), _instance("tautogram", initial="s")
    first, _ = compose([lipogram, tautogram])
    assert first[0].seed == 0
    reseeded = [c.model_copy(update={"seed": 99}) for c in (lipogram, tautogram)]
    again, _ = compose(reseeded)
    assert again == tuple(reseeded) and again[0].seed == 99


# --- the conditioned frame draw (ruling R63) ------------------------------------------------


def test_a_frame_that_already_composes_is_kept() -> None:
    frame = _instance("anaphora", opening="shall", unit="line")
    assert condition_frame(frame, [_instance("bivocalic", vowels="ai")]) == frame


def test_a_contradicting_frame_is_redrawn_from_its_own_samplers_until_it_composes() -> None:
    lipogram = _instance("lipogram", forbidden="e")
    frame = mint("acrostic", "en", 0, "hard")
    frame = frame.model_copy(update={"params": {**frame.params, "target": "evergreen"}})
    chosen = condition_frame(frame, [lipogram])
    target = str(chosen.params["target"])
    assert chosen != frame and "e" not in target
    assert 9 <= len(target) <= 12  # the hard acrostic sampler's lengths
    assert (chosen.seed, chosen.level, chosen.word_floor) == (frame.seed, "hard", None)
    _meets(composite_witness([chosen, lipogram], "en"), [chosen, lipogram])
    assert condition_frame(frame, [lipogram]) == chosen  # deterministic in the inputs


def test_a_frame_no_draw_can_meet_raises_after_its_attempts() -> None:
    """Every line of an acrostic opens with its target's letters, which a tautogram fixes to one
    letter: no drawn everyday target is that letter repeated."""
    frame, tautogram = (
        _instance("acrostic", target="moon", unit="line"),
        _instance("tautogram", initial="s"),
    )
    with pytest.raises(NoFrameDraw, match=f"{FRAME_ATTEMPTS} draws"):
        condition_frame(frame, [tautogram])
    with pytest.raises(TooFewWords):
        condition_frame(
            frame, [_instance("tautogram", initial="x"), _instance("univocalic", vowel="u")]
        )


def test_compose_refuses_a_redundant_draw_and_conditions_the_frame() -> None:
    with pytest.raises(Redundant):
        compose([_instance("univocalic", vowel="e"), _instance("lipogram", forbidden="a")])
    lipogram = _instance("lipogram", forbidden="e")
    frame = _instance("anaphora", opening="tree", unit="line")
    components, text = compose([frame, lipogram])
    assert components[1] == lipogram and "e" not in str(components[0].params["opening"])
    _meets(text, components)


def test_every_excluded_pair_is_in_no_allowed_shape_at_its_levels() -> None:
    shapes = {level: allowed_shapes(3, level) for level in LEVELS}
    for pair in composition().excluded:
        for level in LEVELS:
            excluded = level in pair.shares
            assert allowed_shape(pair.rows, level) == (not excluded), (pair.rows, level)
            if excluded:
                assert not any(set(pair.rows) <= set(s) for s in shapes[level]), (pair.rows, level)


def test_composed_instances_share_no_params_with_the_memo_or_the_caller() -> None:
    def draw() -> list[Instance]:
        return [_instance("lipogram", forbidden="e"), _instance("tautogram", initial="s")]

    given = draw()
    first, _ = compose(given)
    first[0].params["forbidden"] = "z"
    given[1].params["initial"] = "q"
    again, _ = compose(draw())
    assert again == tuple(draw())


# --- the pair table (spec D8: every allowed shape yields a witness for most seeds) ----------


_REGENERATE = "regenerate with: uv run python -m denckring_bench.composition"


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("pair", composable_pairs(), ids="+".join)
def test_a_pair_under_half_is_excluded_with_its_share_and_no_exclusion_is_stale(
    pair: tuple[str, str], level: Level
) -> None:
    measured, reason = measure(pair, level)
    recorded = pair_share(*pair, level)
    if measured < MIN_PAIR_SHARE:
        assert recorded == round(measured, 2), f"exclude {pair} at {level}: {measured:.2f}; " + (
            _REGENERATE
        )
        (entry,) = [e for e in composition().excluded if e.rows == pair]
        if next(iter(entry.shares)) == level:
            assert entry.reason == reason, f"{pair}: the reason is now {reason!r}; {_REGENERATE}"
    else:
        assert recorded is None, f"stale: {pair} yields {measured:.2f} at {level}; {_REGENERATE}"


@pytest.mark.parametrize("level", LEVELS)
def test_most_three_row_draws_yield_a_composite(level: Level) -> None:
    """k = 3: a shape drawn uniformly from the allowed ones, per seed; at least half yield a
    composite (the share is in the K1 report)."""
    shapes = allowed_shapes(3, level)
    assert shapes
    hits = 0
    for seed in PAIR_SEEDS:
        shape = random.Random(f"compose:3:{seed}:{level}").choice(shapes)
        try:
            compose([mint(p, "en", seed, level) for p in shape])
        except NoWitness:
            continue
        hits += 1
    assert hits / len(PAIR_SEEDS) >= MIN_PAIR_SHARE, hits


def test_every_exclusion_names_a_composable_pair() -> None:
    pairs = set(composable_pairs())
    for pair in composition().excluded:
        assert pair.rows in pairs, pair.rows
        assert role(pair.rows[0]) != "solo" and role(pair.rows[1]) != "solo"
