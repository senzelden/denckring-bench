"""The lipogram suite (spec D10): the draw, minting, the witness proof, the prompt and its
snapshot. The template's D6 guards are in `test_templates.py`. No network."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pytest
import versioned_snapshot
from denckring import check
from denckring.core.errors import InvalidParams
from denckring.core.registry import all_procedures
from typer.testing import CliRunner

from denckring_bench import lipograms as lipograms_module
from denckring_bench.cli import app
from denckring_bench.levels import count_words
from denckring_bench.lipograms import (
    LETTERS,
    LIPOGRAM_WORDS,
    MAX_ATTEMPTS,
    MIN_WORDS_LEFT,
    PROCEDURE_ID,
    SIZES,
    LipogramMismatch,
    NoLipogramDraw,
    drawing_constants,
    free_words,
    lipogram_key,
    mint_lipogram,
    witness,
    words_left,
)
from denckring_bench.mint import Instance, lexicon, mint, mintable_pool, rng_key
from denckring_bench.prompts import _FENCE_INSTRUCTION, LIPOGRAM_TEMPLATE_VERSION, render_prompt
from denckring_bench.run import plan_instances
from denckring_bench.templates import (
    UnsetTemplateParameter,
    data_dir,
    lipogram_templates,
    render_hint,
    show_letters,
)
from denckring_bench.transforms import TRANSFORM_ROWS

#: Seeds per size the proof and the draw tests run over (the brief's 60).
PROOF_SEEDS = range(60)


def test_the_constants_are_spec_d10s() -> None:
    assert (SIZES, LETTERS, MIN_WORDS_LEFT, LIPOGRAM_WORDS, MAX_ATTEMPTS) == (
        (1, 2, 3, 4),
        "etaoinshr",
        250,
        150,
        100,
    )
    assert PROCEDURE_ID == "consonantal_lipogram"


# --- the lexicon -----------------------------------------------------------------------------


def test_words_left_counts_the_mint_lexicon_words_free_of_every_letter() -> None:
    """The lexicon is the one `mint` draws targets from, not a second derivation."""
    for letters in ("e", "ts", "eist", "niae"):
        free = [w for w in lexicon("en") if not any(c in w for c in letters)]
        assert list(free_words(letters, "en")) == free
        assert words_left(letters, "en") == len(free)
    assert words_left("", "en") == len(lexicon("en"))


# --- the draw --------------------------------------------------------------------------------


@pytest.mark.parametrize("size", SIZES)
def test_every_draw_is_distinct_common_letters_that_meet_the_floor(size: int) -> None:
    for seed in PROOF_SEEDS:
        forbidden = mint_lipogram(size, "en", seed).params["forbidden"]
        assert len(forbidden) == size and len(set(forbidden)) == size, "no repeated letter"
        assert set(forbidden) <= set(LETTERS)
        assert words_left(forbidden, "en") >= MIN_WORDS_LEFT, (size, seed, forbidden)


@pytest.mark.parametrize("size", SIZES)
def test_minting_is_deterministic_per_seed_and_varies_across_seeds(size: int) -> None:
    assert mint_lipogram(size, "en", 7) == mint_lipogram(size, "en", 7)
    draws = {mint_lipogram(size, "en", seed).params["forbidden"] for seed in range(20)}
    assert len(draws) > 1


def test_letters_keep_their_draw_order() -> None:
    """`forbidden` is the letters in draw order, not sorted: the first unrejected sample."""
    for size in SIZES:
        for seed in range(10):
            rng = random.Random(lipogram_key(seed, size, "en"))
            while True:
                letters = "".join(rng.sample(LETTERS, size))
                if words_left(letters, "en") >= MIN_WORDS_LEFT:
                    break
            assert mint_lipogram(size, "en", seed).params["forbidden"] == letters


def test_the_suite_has_its_own_generator() -> None:
    """No row is named `lipograms`, so the key never equals a constraints or transform row's,
    and each size has its own."""
    assert "lipograms" not in all_procedures()
    keys = {lipogram_key(1, size, "en") for size in SIZES}
    assert len(keys) == len(SIZES)
    assert not keys & {rng_key(pid, "en", 1) for pid in all_procedures()}


def test_a_set_below_the_floor_is_redrawn_not_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def few_at_first(letters: str, lang: Any) -> int:
        calls.append(letters)
        return 0 if len(calls) <= 3 else MIN_WORDS_LEFT

    monkeypatch.setattr(lipograms_module, "words_left", few_at_first)
    instance = mint_lipogram(2, "en", 5)
    rng = random.Random(lipogram_key(5, 2, "en"))
    samples = ["".join(rng.sample(LETTERS, 2)) for _ in range(4)]
    assert calls == samples, "redrawn from the same generator"
    assert instance.params["forbidden"] == samples[3]


def test_exhausting_the_attempts_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def none_left(letters: str, lang: Any) -> int:
        calls.append(letters)
        return MIN_WORDS_LEFT - 1

    monkeypatch.setattr(lipograms_module, "words_left", none_left)
    with pytest.raises(NoLipogramDraw):
        mint_lipogram(4, "en", 1)
    assert len(calls) == MAX_ATTEMPTS


@pytest.mark.parametrize("size", [0, 5])
def test_a_size_off_the_ladder_is_refused(size: int) -> None:
    with pytest.raises(ValueError):
        mint_lipogram(size, "en", 1)


# --- the proof -------------------------------------------------------------------------------


@pytest.mark.parametrize("size", SIZES)
def test_every_witness_passes_the_checker_and_the_floor(size: int) -> None:
    for seed in PROOF_SEEDS:
        instance = mint_lipogram(size, "en", seed)
        text = witness(instance)
        assert check(PROCEDURE_ID, text, lang="en", **instance.params).satisfied, (size, seed)
        assert count_words(text, "en") >= LIPOGRAM_WORDS, (size, seed)
        assert set(text.split()) <= set(free_words(instance.params["forbidden"], "en"))


def test_the_witness_is_seeded_by_the_instance() -> None:
    assert witness(mint_lipogram(2, "en", 1)) == witness(mint_lipogram(2, "en", 1))
    by_letter: dict[str, Instance] = {}
    for seed in range(40):
        instance = mint_lipogram(1, "en", seed)
        first = by_letter.setdefault(instance.params["forbidden"], instance)
        if first is not instance:
            assert witness(first) != witness(instance), "same letters, another seed's order"
            return
    pytest.fail("no two seeds drew the same letter")


def test_a_witness_failure_at_minting_is_an_error_never_a_redraw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def wrong(instance: Instance) -> str:
        forbidden = str(instance.params["forbidden"])
        calls.append(forbidden)
        return " ".join([forbidden] * LIPOGRAM_WORDS)  # every letter forbidden

    monkeypatch.setattr(lipograms_module, "witness", wrong)
    with pytest.raises(LipogramMismatch):
        mint_lipogram(2, "en", 1)
    assert len(calls) == 1, "one proof attempt, no redraw"


def test_a_short_witness_fails_the_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lipograms_module, "count_words", lambda text, lang: LIPOGRAM_WORDS - 1)
    with pytest.raises(LipogramMismatch):
        lipograms_module.prove(mint_lipogram(1, "en", 1))


# --- the instance ----------------------------------------------------------------------------


def test_a_lipogram_instance_serialises_with_its_suite() -> None:
    instance = mint_lipogram(3, "en", 1)
    data = json.loads(instance.model_dump_json())
    assert (data["suite"], data["level"], data["word_floor"]) == ("lipograms", "easy", None)
    assert Instance.model_validate_json(instance.model_dump_json()) == instance
    assert "suite" not in json.loads(mint("lipogram", "en", 1).model_dump_json())


@pytest.mark.parametrize(
    "change",
    [
        {"params": {}},
        {"params": {"forbidden": 3}},
        {"params": {"forbidden": "e", "fold_diacritics": False}},
        {"origin": "fixture", "seed": None},
        {"level": "hard", "word_floor": 300},
        {"level": "medium"},
    ],
)
def test_a_lipogram_instance_is_minted_at_easy_with_letters_and_no_floor(
    change: dict[str, Any],
) -> None:
    good = mint_lipogram(2, "en", 1).model_dump()
    Instance.model_validate(good)
    with pytest.raises(ValueError):
        Instance.model_validate({**good, **change})


# --- the prompt ------------------------------------------------------------------------------


@pytest.mark.parametrize("size", SIZES)
def test_the_prompt_quotes_every_letter_and_never_the_raw_string(size: int) -> None:
    for seed in range(10):
        instance = mint_lipogram(size, "en", seed)
        forbidden = instance.params["forbidden"]
        prompt = render_prompt(instance)
        for letter in forbidden:
            assert f'"{letter}"' in prompt
        template = lipogram_templates("en")[PROCEDURE_ID]
        task = template.format(words=LIPOGRAM_WORDS, forbidden=show_letters(forbidden))
        assert prompt.startswith(task + "\n\n"), "the letters render quoted, one by one"
        if size > 1:
            assert f'"{forbidden}"' not in prompt and f" {forbidden} " not in prompt


def test_show_letters_names_one_letter_or_any_of_several_each_quoted() -> None:
    """Ruling R77: a one-letter prompt reads naturally."""
    assert show_letters("r") == 'the letter "r"'
    assert show_letters("et") == 'any of the letters "e", "t"'


def test_a_one_letter_prompt_names_the_letter() -> None:
    instance = mint_lipogram(1, "en", 1)
    assert f'never uses the letter "{instance.params["forbidden"]}",' in render_prompt(instance)
    assert "any of the letters" not in render_prompt(instance)


def test_the_pinned_constants_cover_the_lexicon(monkeypatch: pytest.MonkeyPatch) -> None:
    """A change in the upstream word data changes the pinned constants, so the pin and the
    snapshot cue a version bump."""
    before = drawing_constants()
    monkeypatch.setattr(lipograms_module, "lexicon", lambda lang: lexicon(lang)[1:])
    assert drawing_constants() != before


def test_the_prompt_is_the_task_with_the_suites_floor_then_the_fence_instruction() -> None:
    instance = mint_lipogram(2, "en", 3)
    task = render_hint(
        PROCEDURE_ID, "en", instance.params, suite="lipograms", stated={"words": LIPOGRAM_WORDS}
    )
    assert render_prompt(instance) == f"{task}\n\n{_FENCE_INSTRUCTION['en']}"
    assert f"at least {LIPOGRAM_WORDS} words" in task
    assert "numerals" not in task, "no separate levels floor line"


def test_the_suites_floor_is_stated_not_a_parameter() -> None:
    with pytest.raises(UnsetTemplateParameter) as raised:
        render_hint(PROCEDURE_ID, "en", {"forbidden": "et"}, suite="lipograms")
    assert raised.value.param == "words"
    with pytest.raises(ValueError):
        render_hint(PROCEDURE_ID, "en", {"forbidden": "et"}, stated={"words": 150})
    with pytest.raises(InvalidParams):
        render_hint(PROCEDURE_ID, "en", {"forbidden": "et", "words": 150}, suite="lipograms")


def test_the_constraints_prompt_of_the_same_row_is_unchanged() -> None:
    """The pool's consonantal lipogram keeps the constraints hint and its raw rendering."""
    assert PROCEDURE_ID in {row.procedure_id for row in mintable_pool("en")[0]}
    instance = mint(PROCEDURE_ID, "en", 1)
    assert instance.suite is None
    assert f'"{instance.params["forbidden"]}"' in render_prompt(instance)


def _lipogram_digest() -> str:
    path = data_dir().joinpath("lipograms.en.toml")
    constants = json.dumps(drawing_constants(), sort_keys=True)
    return hashlib.sha256(path.read_bytes() + b"\0" + constants.encode()).hexdigest()


def test_lipogram_text_and_draws_are_pinned_to_their_version() -> None:
    """The version covers the template file, the drawing constants and the letters' rendering:
    a change forces a bump. The drawing code is covered by the snapshot below."""
    assert (
        LIPOGRAM_TEMPLATE_VERSION,
        show_letters("r"),
        show_letters("ab"),
        _lipogram_digest(),
    ) == (
        "2",
        'the letter "r"',
        'any of the letters "a", "b"',
        "078e0f59b36baff56a5d073f3d739a45886c4d52e52ca395568974e55642672f",
    ), "lipogram text or draws changed: bump LIPOGRAM_TEMPLATE_VERSION and update this pin"


#: Every size, seeds `SNAPSHOT_SEEDS`: each instance's JSON and its prompt, with the digest the
#: pin above covers, as written at the version it records, with an append-only history of each
#: version's content digest. Regenerate after a deliberate change, with the version bumped first
#: (`write_snapshot` refuses new content under a recorded version):
#: `uv run python -c "import test_lipograms as t; t.write_snapshot()"` from `tests/`.
SNAPSHOT = Path(__file__).parent / "data" / "lipogram-snapshot.json"
SNAPSHOT_SEEDS = (1, 2)


def _snapshot_versions() -> dict[str, str]:
    return {"lipogram_template_version": LIPOGRAM_TEMPLATE_VERSION}


def _snapshot() -> dict[str, Any]:
    entries = [
        {"instance": json.loads(i.model_dump_json()), "prompt": render_prompt(i)}
        for size in SIZES
        for seed in SNAPSHOT_SEEDS
        for i in [mint_lipogram(size, "en", seed)]
    ]
    return {"text": {"templates_and_constants": _lipogram_digest()}, "entries": entries}


def write_snapshot() -> None:
    versioned_snapshot.write(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_lipogram_instances_and_prompts_match_their_snapshot() -> None:
    """Any change to the draw, the prompt or the pinned text fails here until
    LIPOGRAM_TEMPLATE_VERSION is bumped and the snapshot rewritten with it."""
    versioned_snapshot.check(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_the_lipogram_template_is_the_suites_one_row() -> None:
    assert set(lipogram_templates("en")) == {PROCEDURE_ID}
    assert not set(lipogram_templates("en")) & set(TRANSFORM_ROWS)


# --- not yet run -----------------------------------------------------------------------------


def test_the_suite_is_refused_by_the_run_until_it_is_wired() -> None:
    """Never run as the constraints suite under another name."""
    with pytest.raises(ValueError, match="lipogram"):
        plan_instances([], lang="en", seed=1, n=1, origin="minted", suite="lipograms")
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--suite", "lipograms"])
    assert result.exit_code == 2 and "cannot be run yet" in " ".join(result.output.split())
