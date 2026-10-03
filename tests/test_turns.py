"""The turns suite (spec D11 §5): the draw, the turns and the control, their witnesses, the
prompts and their snapshot, the conversation driver, the records and the aggregates. The
templates' D6 guards are in `test_templates.py`; the backends' four-turn histories in
`test_models.py` and `test_ollama.py`. No network."""

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import versioned_snapshot
from denckring import check
from pydantic import ValidationError
from typer.testing import CliRunner

from denckring_bench import manifest as manifest_module
from denckring_bench import run as run_module
from denckring_bench import turns as turns_module
from denckring_bench.cli import app
from denckring_bench.fakes import (
    ConversationFake,
    apply_fake,
    forgetful,
    forgetful_fake,
    golden_fake,
    turn_witness_fake,
    witness_fake,
)
from denckring_bench.levels import ABOVE_WORD_CEILING, BELOW_WORD_FLOOR, count_words
from denckring_bench.lipograms import (
    FORBIDDEN_LETTER,
    MIN_WORDS_LEFT,
    ceiling_of,
    lipogram_rows,
    mint_lipogram,
    words_left,
)
from denckring_bench.manifest import Aggregates, InstanceRecord, Manifest, RunResult
from denckring_bench.mint import Instance, mintable_pool
from denckring_bench.models import (
    FAKE_BACKEND,
    Completion,
    ModelCallError,
    SamplingParams,
    Turn,
)
from denckring_bench.prompts import TURN_PLACEHOLDER, TURNS_TEMPLATE_VERSION, render_prompt
from denckring_bench.run import instance_seed, plan_instances, run, run_task
from denckring_bench.taxonomy import failure_class, mapped_rules, turns_rules
from denckring_bench.templates import show_letters, turns_template_path
from denckring_bench.transforms import transform_rows
from denckring_bench.turns import (
    CONTROL_WORDS,
    PROCEDURE_ID,
    TURN_CEILING,
    TURN_WORDS,
    TURNS,
    TurnsMismatch,
    constants,
    draw,
    is_control,
    is_conversation,
    mint_control,
    mint_conversation,
    part_of,
    turn_instance,
    turns_rows,
    witness,
)

#: Seeds the proof and the draw tests run over.
PROOF_SEEDS = range(30)


# --- the draw --------------------------------------------------------------------------------


def test_the_constants_are_spec_d11s() -> None:
    assert (TURNS, TURN_WORDS, TURN_CEILING) == (4, 80, 100)
    assert (CONTROL_WORDS, ceiling_of(CONTROL_WORDS)) == (320, 352)
    assert PROCEDURE_ID == "consonantal_lipogram"


@pytest.mark.parametrize("seed", PROOF_SEEDS)
def test_the_draw_is_d10s_four_letter_set_in_draw_order(seed: int) -> None:
    """A conversation forbids the size ladder's 4-letter set for its seed, in the order D10
    drew it, and each turn's set is the first t letters."""
    conversation = mint_conversation("en", seed)
    letters = conversation.params["forbidden"]
    assert letters == mint_lipogram(TURNS, "en", seed).params["forbidden"] == draw("en", seed)
    assert len(set(letters)) == TURNS
    for t in range(1, TURNS + 1):
        assert turn_instance(conversation, t).params["forbidden"] == letters[:t]
    assert mint_control("en", seed).params == conversation.params


@pytest.mark.parametrize("seed", PROOF_SEEDS)
def test_every_turns_set_leaves_the_floors_words(seed: int) -> None:
    letters = draw("en", seed)
    for t in range(1, TURNS + 1):
        assert words_left(letters[:t], "en") >= MIN_WORDS_LEFT


def test_minting_is_deterministic_and_varies_across_seeds() -> None:
    assert mint_conversation("en", 3) == mint_conversation("en", 3)
    assert len({draw("en", seed) for seed in PROOF_SEEDS}) > 1


# --- instances -------------------------------------------------------------------------------


def test_a_conversation_and_its_control_serialise_flagged_by_their_turns() -> None:
    conversation, control = mint_conversation("en", 1), mint_control("en", 1)
    talk, alone = json.loads(conversation.model_dump_json()), json.loads(control.model_dump_json())
    assert (talk["suite"], talk["turns"], talk["words"]) == ("turns", TURNS, TURN_WORDS)
    assert (alone["suite"], alone["turns"], alone["words"]) == ("turns", 1, CONTROL_WORDS)
    assert "turn" not in talk and "turn" not in alone
    assert Instance.model_validate(talk) == conversation
    assert is_conversation(conversation) and not is_control(conversation)
    assert is_control(control) and not is_conversation(control)
    assert not is_conversation(turn_instance(conversation, 2))


@pytest.mark.parametrize(
    "change",
    [
        {"turns": None},
        {"words": None},
        {"level": "medium"},
        {"params": {"forbidden": "abc"}},  # a 4-turn conversation forbids 4 letters
        {"params": {"forbidden": "abcd", "x": 1}},
        {"turn": 5},
        {"turn": 2},  # turn 2 forbids two letters, not four
        {"turns": 0},
    ],
)
def test_an_inconsistent_turns_instance_is_refused(change: dict[str, Any]) -> None:
    data = {**mint_conversation("en", 1).model_dump(), **change}
    with pytest.raises(ValueError):
        Instance.model_validate(data)


def test_turns_belong_to_the_turns_suite_alone() -> None:
    data = mint_lipogram(2, "en", 1).model_dump()
    for change in ({"turns": 4}, {"turn": 1}):
        with pytest.raises(ValueError, match="turns"):
            Instance.model_validate({**data, **change})


def test_a_turn_is_built_only_from_a_conversation_and_within_it() -> None:
    conversation = mint_conversation("en", 1)
    for bad in (0, TURNS + 1):
        with pytest.raises(ValueError):
            turn_instance(conversation, bad)
    with pytest.raises(ValueError, match="conversation"):
        turn_instance(mint_control("en", 1), 1)
    with pytest.raises(ValueError, match="turn by turn"):
        part_of(conversation)


# --- the proof -------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", PROOF_SEEDS)
def test_every_turn_and_control_witness_passes_its_checker_and_window(seed: int) -> None:
    conversation = mint_conversation("en", seed)
    tasks = [turn_instance(conversation, t) for t in range(1, TURNS + 1)]
    for task, floor, ceiling in [
        *((t, TURN_WORDS, TURN_CEILING) for t in tasks),
        (mint_control("en", seed), CONTROL_WORDS, ceiling_of(CONTROL_WORDS)),
    ]:
        text = witness(task)
        assert check(PROCEDURE_ID, text, lang="en", **task.params).satisfied
        assert floor <= count_words(text, "en") <= ceiling


def test_each_turns_witness_is_its_own_order() -> None:
    conversation = mint_conversation("en", 1)
    texts = [witness(turn_instance(conversation, t)) for t in range(1, TURNS + 1)]
    assert len(set(texts)) == TURNS
    assert witness(turn_instance(conversation, 2)) == witness(turn_instance(conversation, 2))


def test_a_witness_failure_at_minting_is_an_error_never_a_redraw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Red-proof of the proof: a turn witness holding a forbidden letter is refused."""
    real = turns_module.witness

    def stray(instance: Instance) -> str:
        text = real(instance)
        return f"{instance.params['forbidden'][-1]}{text}" if instance.turn == 3 else text

    monkeypatch.setattr(turns_module, "witness", stray)
    with pytest.raises(TurnsMismatch, match="continuation"):
        mint_conversation("en", 1)
    mint_control("en", 1)


def test_a_witness_outside_its_window_fails_the_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    real = turns_module.witness
    monkeypatch.setattr(turns_module, "witness", lambda i: f"{real(i)} {real(i)}")
    with pytest.raises(TurnsMismatch):
        mint_control("en", 1)


# --- the prompts -----------------------------------------------------------------------------


def _named(prompt: str) -> list[str]:
    """The letters a prompt names, in order."""
    return re.findall(r'"([a-z])"', prompt)


def test_each_turn_names_only_the_letter_it_adds() -> None:
    """Spec D11 §5: turn t states its own letter and none of the earlier ones, so over the
    conversation every letter it grades is stated exactly once, at the turn it joins."""
    for seed in PROOF_SEEDS:
        conversation = mint_conversation("en", seed)
        letters = conversation.params["forbidden"]
        prompts = [render_prompt(turn_instance(conversation, t)) for t in range(1, TURNS + 1)]
        assert [_named(p) for p in prompts] == [[letter] for letter in letters]
        assert _named(render_prompt(mint_control("en", seed))) == list(letters)


def test_the_restating_guard_fails_a_prompt_that_restates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red-proof: a continuation naming its whole set fails the guard above."""
    monkeypatch.setattr(turns_module, "stated_letters", lambda i: i.params["forbidden"])
    monkeypatch.setattr("denckring_bench.prompts.stated_letters", turns_module.stated_letters)
    conversation = mint_conversation("en", 1)
    prompt = render_prompt(turn_instance(conversation, 3))
    assert (
        _named(prompt)
        == list(conversation.params["forbidden"][:3])
        != [conversation.params["forbidden"][2]]
    )


def test_the_prompts_read_as_the_template_with_window_and_fence() -> None:
    conversation, control = mint_conversation("en", 1), mint_control("en", 1)
    letters = conversation.params["forbidden"]
    opening = render_prompt(turn_instance(conversation, 1))
    assert opening.startswith("Write the opening of a story, at least 80 and at most 100 words")
    assert show_letters(letters[0]) in opening and "```" in opening
    later = render_prompt(turn_instance(conversation, 4))
    assert later.startswith("Continue the story") and "also never use" in later
    assert f"{show_letters(letters[3])}, in any case" in later
    assert "at least 320 and at most 352 words" in render_prompt(control)
    assert show_letters(letters) in render_prompt(control)


def test_a_conversation_renders_turn_by_turn() -> None:
    with pytest.raises(ValueError, match="turn by turn"):
        render_prompt(mint_conversation("en", 1))


def _turns_digest() -> str:
    path = turns_template_path("en")
    pinned = json.dumps([constants(), TURN_PLACEHOLDER], sort_keys=True)
    return hashlib.sha256(path.read_bytes() + b"\0" + pinned.encode()).hexdigest()


def test_turns_text_and_draws_are_pinned_to_their_version() -> None:
    """The version covers the template file, the drawing constants, the placeholder a refused
    or empty turn goes back as (ruling R125) and the letters' rendering; the draw and witness
    code are covered by the snapshot below."""
    assert (
        TURNS_TEMPLATE_VERSION,
        show_letters("r"),
        show_letters("ab"),
        _turns_digest(),
    ) == (
        "2",
        'the letter "r"',
        'any of the letters "a", "b"',
        "fddfbdf86e6c31aead6c8f92a2d8f2bbc3d60f4296aa5b47e3d35b7948e2936b",
    ), "turns text or draws changed: bump TURNS_TEMPLATE_VERSION and update this pin"


#: Seeds `SNAPSHOT_SEEDS`: each conversation's and control's JSON, every prompt and every
#: witness's hash, written at the version it records, with an append-only history. Regenerate
#: after a deliberate change, with the version bumped first:
#: `uv run python -c "import test_turns as t; t.write_snapshot()"` from `tests/`.
SNAPSHOT = Path(__file__).parent / "data" / "turns-snapshot.json"
SNAPSHOT_SEEDS = (1, 2)


def _snapshot_versions() -> dict[str, str]:
    return {"turns_template_version": TURNS_TEMPLATE_VERSION}


def _entry(instance: Instance) -> dict[str, Any]:
    return {
        "prompt": render_prompt(instance),
        "witness_sha256": hashlib.sha256(witness(instance).encode()).hexdigest(),
    }


def _snapshot() -> dict[str, Any]:
    entries = []
    for seed in SNAPSHOT_SEEDS:
        conversation, control = mint_conversation("en", seed), mint_control("en", seed)
        entries.append(
            {
                "conversation": json.loads(conversation.model_dump_json()),
                "turns": [_entry(turn_instance(conversation, t)) for t in range(1, TURNS + 1)],
                "control": json.loads(control.model_dump_json()),
                "control_turn": _entry(control),
            }
        )
    return {"text": {"templates_and_constants": _turns_digest()}, "entries": entries}


def write_snapshot() -> None:
    versioned_snapshot.write(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_turns_instances_and_prompts_match_their_snapshot() -> None:
    versioned_snapshot.check(SNAPSHOT, _snapshot_versions(), _snapshot())


# --- the run ---------------------------------------------------------------------------------

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 3, tzinfo=UTC)
ROWS = turns_rows("en")[0]

Fake = Callable[[Sequence[Any]], Any]


def _plan(n: int = 1, seed: int = 1) -> list[Instance]:
    plan = plan_instances(ROWS, lang="en", seed=seed, n=n, origin="minted", suite="turns")
    assert all(isinstance(i, Instance) for i in plan)
    return list(plan)


def _run(fake: Fake | Any, *, n: int = 1, limit: int | None = None) -> RunResult:
    model = fake(_plan(n)) if callable(fake) else fake
    return run(
        ROWS, model, PARAMS, lang="en", seed=1, n=n, origin="minted", limit=limit,
        excluded=[], clock=lambda: CLOCK, suite="turns",
    )  # fmt: skip


def test_the_suite_has_one_row_proven_by_construction() -> None:
    rows, excluded = turns_rows("en")
    assert [r.procedure_id for r in rows] == [PROCEDURE_ID] and excluded == []
    assert not rows[0].external_proof
    rows, excluded = turns_rows("de")
    assert rows == [] and [e.procedure_id for e in excluded] == [PROCEDURE_ID]


def test_the_plan_pairs_each_conversation_with_its_control() -> None:
    plan = _plan(n=3, seed=7)
    expected = []
    for k in range(3):
        seed = instance_seed(7, k)
        expected += [mint_conversation("en", seed), mint_control("en", seed)]
    assert plan == expected
    assert [i.turns for i in plan] == [TURNS, 1] * 3


@pytest.mark.parametrize("change", [{"level": "medium"}, {"compose": 2}, {"origin": "fixture"}])
def test_turns_are_minted_easy_and_not_composed(change: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {"lang": "en", "seed": 1, "n": 1, "origin": "minted"}
    with pytest.raises(ValueError, match="turns"):
        plan_instances(ROWS, **{**kwargs, **change}, suite="turns")


def test_the_turns_plan_refuses_another_row() -> None:
    rows = mintable_pool("en")[0][:1]
    with pytest.raises(ValueError, match="one row"):
        plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="turns")


def test_the_witness_fake_passes_every_turn_conversation_and_control() -> None:
    result = _run(turn_witness_fake, n=2)
    agg = result.aggregates
    assert agg.turns is not None
    talks = agg.turns.conversations
    assert (talks.conversations, talks.scored, talks.pass_at_1, talks.score_at_1) == (2, 2, 1, 1)
    assert talks.pass_at_1_low is not None and talks.pass_at_1_high == 1.0
    assert set(agg.turns.by_turn) == {str(t) for t in range(1, TURNS + 1)}
    for number, turn in agg.turns.by_turn.items():
        assert (turn.floor, turn.ceiling, turn.scored, turn.pass_at_1) == (80, 100, 2, 1.0)
        assert turn.letter_avoidance.hits == 0 and turn.letter_avoidance.answers == 2
        assert (turn.earlier_letters is None) == (number == "1")
    assert agg.turns.control is not None
    assert (agg.turns.control.floor, agg.turns.control.ceiling) == (320, 352)
    assert agg.turns.control.pass_at_1 == 1.0
    assert agg.turns.earlier_letters is not None and agg.turns.earlier_letters.hits == 0
    # Ruling R121: the single-row aggregates count answers, every turn and every control.
    assert (agg.instances, agg.scored, agg.pass_at_1) == (2 * (TURNS + 1), 2 * (TURNS + 1), 1)
    assert agg.pass_at_1_low is None and agg.letter_avoidance is None and agg.by_size is None
    for record in result.records:
        assert (record.row_shape, record.level_proof, record.repairs) == ("open", None, [])
    assert set(agg.by_proof) == {"constructed"}
    assert RunResult.model_validate_json(result.model_dump_json()) == result


def test_the_forgetful_fake_fails_retention_and_nothing_else() -> None:
    """A model that keeps only the newest letter passes every first turn and control, fails
    every later turn on the earlier letters alone: retention, not the newest letter."""
    agg = _run(forgetful_fake, n=3).aggregates
    assert agg.turns is not None
    assert agg.turns.conversations.pass_at_1 == 0.0
    by_turn = agg.turns.by_turn
    assert by_turn["1"].pass_at_1 == 1.0
    for number in ("2", "3", "4"):
        turn = by_turn[number]
        assert turn.pass_at_1 == 0.0 and turn.letter_avoidance.hits > 0
        assert turn.earlier_letters is not None and turn.newest_letter is not None
        assert turn.earlier_letters.hits == turn.letter_avoidance.hits
        assert turn.newest_letter.hits == 0 and turn.newest_letter.avoidance_ratio == 1.0
        assert turn.earlier_letters.avoidance_ratio is not None
        assert turn.earlier_letters.avoidance_ratio < 0.5
    assert agg.turns.earlier_letters is not None and agg.turns.newest_letter is not None
    assert agg.turns.newest_letter.hits == 0 and agg.turns.earlier_letters.hits > 0
    assert agg.turns.control is not None and agg.turns.control.pass_at_1 == 1.0
    assert set(agg.violation_rules) == {FORBIDDEN_LETTER}
    assert agg.failure_classes == {failure_class(FORBIDDEN_LETTER): 3 * (TURNS - 1)}


def test_retention_splits_the_hits_between_earlier_letters_and_the_newest() -> None:
    """The opposite slip to the forgetful fake's: each later turn keeps the earlier letters and
    slips on the one it names, so every hit is the newest letter's (ruling R122)."""

    def slip_on_newest(task: Instance) -> str:
        if task.turn is None or task.turn == 1:
            return witness(task)
        letters = task.params["forbidden"]
        earlier = task.model_copy(update={"params": {"forbidden": letters[:-1]}, "turn": 1})
        return f"{letters[-1]}{witness(earlier)}"  # free of the earlier letters, not the newest

    agg = _run(_scripted(slip_on_newest), n=2).aggregates
    assert agg.turns is not None
    for number in ("2", "3", "4"):
        turn = agg.turns.by_turn[number]
        assert turn.earlier_letters is not None and turn.newest_letter is not None
        assert turn.earlier_letters.hits == 0 and turn.earlier_letters.avoidance_ratio == 1.0
        assert turn.newest_letter.hits == turn.letter_avoidance.hits >= 2
    assert agg.turns.earlier_letters is not None and agg.turns.earlier_letters.hits == 0
    assert agg.turns.newest_letter is not None and agg.turns.newest_letter.hits >= 6


def test_the_forgetful_answer_holds_every_earlier_letter_and_avoids_the_newest() -> None:
    conversation = mint_conversation("en", 1)
    for t in range(1, TURNS + 1):
        task = turn_instance(conversation, t)
        text, letters = forgetful(task), task.params["forbidden"]
        assert letters[-1] not in text and all(letter in text for letter in letters[:-1])
        assert count_words(text, "en") == TURN_WORDS


class _Recording(ConversationFake):
    """`turn_witness_fake`'s answers, recording the history each call came after."""

    def __init__(self, plan: Sequence[Any]) -> None:
        inner = turn_witness_fake(plan)
        super().__init__(inner._answers, "recording")
        self.histories: list[list[str]] = []

    def converse(
        self, history: Sequence[Turn], prompt: str, *, params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:  # fmt: skip
        self.histories.append([t.prompt for t in history])
        return super().converse(history, prompt, params=params, seed=seed)


def test_each_turn_is_asked_after_every_earlier_turn_and_answer() -> None:
    plan = _plan(n=1)
    model = _Recording(plan)
    result = _run(model)
    conversation = plan[0]
    prompts = [render_prompt(turn_instance(conversation, t)) for t in range(1, TURNS + 1)]
    assert model.histories == [prompts[:t] for t in range(TURNS)] + [[]]
    (talk, control) = result.records
    assert [talk.prompt, *(t.prompt for t in talk.later_turns or [])] == prompts
    assert control.later_turns is None and control.prompt == render_prompt(plan[1])


#: What `_Scripted` raises a `ModelCallError` for, in place of an answer.
RAISE = "RAISE"


class _Scripted(ConversationFake):
    def converse(
        self, history: Sequence[Turn], prompt: str, *, params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:  # fmt: skip
        if self._answers[(*(t.prompt for t in history), prompt)] == RAISE:
            raise ModelCallError("connection reset")
        return super().converse(history, prompt, params=params, seed=seed)


def _scripted(texts: Callable[[Instance], str | None]) -> Callable[[Sequence[Any]], Any]:
    """A turns fake answering each turn or control with `texts(task)` in a fence; `None`
    raises a `ModelCallError` for that call."""

    def build(plan: Sequence[Any]) -> ConversationFake:
        answers: dict[tuple[str, ...], str] = {}
        for instance in plan:
            tasks = (
                [instance]
                if is_control(instance)
                else [turn_instance(instance, t) for t in range(1, TURNS + 1)]
            )
            prompts: tuple[str, ...] = ()
            for task in tasks:
                prompts = (*prompts, render_prompt(task))
                text = texts(task)
                answers[prompts] = RAISE if text is None else f"```\n{text}\n```"
        return _Scripted(answers, "scripted")

    return build


def test_a_failed_call_ends_the_conversation_and_leaves_it_unscored() -> None:
    """Ruling R120: the turn left no answer to continue from, so the later turns are never
    asked; the control still runs."""
    result = _run(_scripted(lambda t: None if t.turn == 2 else witness(t)))
    talk, control = result.records
    assert talk.later_turns is not None and len(talk.later_turns) == 1
    assert talk.later_turns[0].error == "ModelCallError: connection reset"
    assert talk.later_turns[0].completion is None and control.report is not None
    agg = result.aggregates
    assert agg.turns is not None
    talks = agg.turns.conversations
    assert (talks.conversations, talks.scored, talks.pass_at_1, talks.pass_at_1_strict) == (
        1, 0, None, 0.0,
    )  # fmt: skip
    assert set(agg.turns.by_turn) == {"1", "2"} and agg.turns.by_turn["2"].scored == 0
    assert (agg.instances, agg.error) == (3, 1)


def test_a_failed_turn_continues_the_conversation() -> None:
    """Ruling R120: every turn is asked whatever the earlier ones scored, so retention is
    measured at every turn; an empty or failed turn fails the conversation."""
    answers = {2: "", 3: "x" * 5}

    def text(task: Instance) -> str:
        return answers.get(task.turn or 0, witness(task))

    result = _run(_scripted(text))
    talk = result.records[0]
    assert talk.later_turns is not None and len(talk.later_turns) == TURNS - 1
    second, third, fourth = talk.later_turns
    assert second.extraction is not None and second.extraction.status == "empty"
    assert third.report is not None and third.length is not None and not third.length.met
    assert fourth.report is not None and fourth.report.satisfied
    agg = result.aggregates
    assert agg.turns is not None
    assert agg.turns.conversations.scored == 0 and agg.turns.conversations.pass_at_1_strict == 0
    assert agg.turns.by_turn["4"].pass_at_1 == 1.0
    assert agg.violation_rules == {BELOW_WORD_FLOOR: 1}


def test_each_turn_is_graded_on_its_own_text_with_its_set_and_window() -> None:
    """A turn's answer is checked with the cumulative set, never the conversation's whole
    one, and held to [80, 100]: one word too many fails with `above_word_ceiling`."""
    conversation = _plan()[0]
    last = conversation.params["forbidden"][-1]

    def text(task: Instance) -> str:
        if task.turn == 1:
            return f"{witness(task)} {last}"  # turn 1's set is one letter: the last is allowed
        if task.turn == 2:
            return " ".join([*witness(task).split(), *witness(task).split()[:21]])  # 101 words
        return witness(task)

    result = _run(_scripted(text))
    talk = result.records[0]
    assert talk.report is not None and talk.report.satisfied
    assert talk.length is not None and talk.length.met
    assert talk.later_turns is not None
    second = talk.later_turns[0].length
    assert second is not None and (second.words, second.ceiling, second.met) == (101, 100, False)
    agg = result.aggregates
    assert agg.violation_rules == {ABOVE_WORD_CEILING: 1}
    assert agg.turns is not None and agg.turns.conversations.pass_at_1 == 0.0


def test_the_turns_suite_has_no_repair(tmp_path: Path) -> None:
    """Ruling R119: repair feedback would restate the letters the suite withholds; so feedback
    modes and replayed first answers, which need repair rounds, are refused too."""
    plan = _plan()
    journal = tmp_path / "journal.jsonl"
    with pytest.raises(ValueError, match="no repair"):
        run(ROWS, turn_witness_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted",
            limit=None, excluded=[], suite="turns", repair_rounds=1, journal=journal)  # fmt: skip
    assert not journal.exists(), "refused before the journal, so before any call"
    with pytest.raises(ValueError, match="no repair"):
        run_task(plan[0], {PROCEDURE_ID: ROWS[0]}, turn_witness_fake(plan), PARAMS,
                 repair_rounds=1)  # fmt: skip
    with pytest.raises(ValueError, match="repair"):
        run(ROWS, turn_witness_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted",
            limit=None, excluded=[], suite="turns", feedback="count")  # fmt: skip


def test_a_limit_keeps_whole_conversations() -> None:
    """Ruling R124: a limit counts whole pairs, so every conversation kept has its control."""
    result = _run(turn_witness_fake, n=3, limit=4)
    kinds: dict[int, list[str]] = {}
    for record in result.records:
        assert isinstance(record.instance, Instance)
        kind = "control" if is_control(record.instance) else "conversation"
        kinds.setdefault(record.instance.seed or 0, []).append(kind)
    assert len(kinds) == 2
    assert all(sorted(k) == ["control", "conversation"] for k in kinds.values())
    agg = result.aggregates
    assert agg.turns is not None and agg.turns.control is not None
    assert agg.turns.control.instances == 2


@pytest.mark.parametrize("limit", [1, 3])
def test_an_odd_limit_is_refused(limit: int) -> None:
    """Ruling R124: an odd limit would cut a conversation from its control."""
    with pytest.raises(ValueError, match="pairs"):
        _run(turn_witness_fake, n=2, limit=limit)


def test_the_run_provenance_reads_every_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every turn's answer, not only the first, carries model provenance (review M2)."""
    seen: list[int] = []
    original = manifest_module.run_provenance

    def spy(records: Sequence[Any]) -> Any:
        seen.append(len(records))
        return original(records)

    monkeypatch.setattr(run_module, "run_provenance", spy)
    _run(turn_witness_fake)
    assert seen == [TURNS + 1]


def test_only_an_earlier_turn_of_a_conversation_takes_the_placeholder() -> None:
    """Ruling R125's mark names turns that a later turn followed, of a conversation only."""
    talk, control = _run(turn_witness_fake).records
    for record, turns in ((talk, [4]), (talk, [0]), (talk, []), (control, [1])):
        data = record.model_dump(mode="json") | {"placeholder_turns": turns}
        with pytest.raises(ValidationError, match="placeholder"):
            InstanceRecord.model_validate(data)
    data = talk.model_dump(mode="json") | {"placeholder_turns": [1, 3]}
    assert InstanceRecord.model_validate(data).placeholder_turns == [1, 3]


def test_the_answers_are_the_turns_and_controls() -> None:
    """The flattened view (ruling R121) is the record's own turns, each with its turn's
    instance, and leaves other records alone."""
    result = _run(turn_witness_fake)
    talk, control = result.records
    from denckring_bench.manifest import _answers

    answers = _answers(result.records)
    assert len(answers) == TURNS + 1 and answers[-1] is control
    assert [a.instance for a in answers[:TURNS]] == [
        turn_instance(talk.instance, t)  # type: ignore[arg-type]
        for t in range(1, TURNS + 1)
    ]
    assert Aggregates.from_records(result.records) == result.aggregates


# --- the record ------------------------------------------------------------------------------


def _record() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(_run(turn_witness_fake).model_dump_json())
    return data


def test_a_conversation_record_holds_every_turn() -> None:
    data = _record()
    talk, control = data["records"]
    assert len(talk["later_turns"]) == TURNS - 1 and talk["repairs"] == []
    assert set(talk["later_turns"][0]) == {
        "prompt", "completion", "error", "extraction", "report", "length",
    }  # fmt: skip
    assert "later_turns" not in control


def test_a_record_refuses_turns_that_do_not_fit() -> None:
    talk, control = _record()["records"]
    InstanceRecord.model_validate(talk)
    for bad in (
        {**talk, "later_turns": None},
        {**talk, "later_turns": talk["later_turns"][:1]},  # ended early with no failed call
        {**talk, "later_turns": [*talk["later_turns"], talk["later_turns"][0]]},
        {**talk, "repairs": [talk["later_turns"][0]]},
        {**control, "later_turns": []},
        {**talk, "error": "ModelCallError: x"},  # a failed call that did not end it
    ):
        with pytest.raises(ValueError):
            InstanceRecord.model_validate(bad)


# --- the manifest and the result -------------------------------------------------------------

_TURNS_MANIFEST = ("turns_template_version", "turns_constants")


def test_a_turns_run_records_its_suite_version_and_constants() -> None:
    m = _run(turn_witness_fake).manifest
    assert (m.suite, m.turns_template_version) == ("turns", TURNS_TEMPLATE_VERSION)
    assert m.turns_constants == constants() and m.letter_frequencies_version is not None
    assert (m.word_floor, m.repair_rounds, m.ladder, m.lipogram_template_version) == (
        None, 0, None, None,
    )  # fmt: skip
    assert m.word_source == turns_module.word_source("en")


def test_other_suites_results_gain_no_turns_keys() -> None:
    rows = mintable_pool("en")[0][:3]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted")
    constraints = run(
        rows, golden_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK,
    )  # fmt: skip
    rows = transform_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="transforms")
    transforms = run(
        rows, apply_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK, suite="transforms",
    )  # fmt: skip
    rows = lipogram_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="lipograms")
    lipograms = run(
        rows, witness_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK, suite="lipograms",
    )  # fmt: skip
    for result in (constraints, transforms, lipograms):
        data = json.loads(result.model_dump_json())
        assert not set(_TURNS_MANIFEST) & set(data["manifest"])
        assert "turns" not in data["aggregates"]
        for record in data["records"]:
            assert "later_turns" not in record
            assert not {"turns", "turn"} & set(record["instance"])
    turned = json.loads(_run(turn_witness_fake).model_dump_json())
    assert set(_TURNS_MANIFEST) <= set(turned["manifest"]) and "turns" in turned["aggregates"]
    own = {"by_size", "letter_avoidance", "by_words", "slip_rate", "by_row", "pass_at_1_low"}
    assert not own & set(turned["aggregates"])


@pytest.mark.parametrize(
    "change",
    [
        {"suite": None},
        {"turns_template_version": None},
        {"turns_constants": None},
        {"turns_constants": {"turns": 4}},
        {"letter_frequencies_version": None},
        {"suite": "lipograms"},
        {"level": "hard"},
        {"word_floor": 80},
        {"repair_rounds": 1, "feedback_template_version": "5"},
        {"compose": 2, "composition_version": "x", "composite_template_version": "1"},
    ],
)  # fmt: skip
def test_a_manifest_refuses_an_inconsistent_turns_suite(change: dict[str, Any]) -> None:
    manifest = _run(turn_witness_fake).manifest.model_dump()
    Manifest.model_validate(manifest)
    with pytest.raises(ValueError):
        Manifest.model_validate({**manifest, **change})


def test_a_constraints_manifest_refuses_turns_fields() -> None:
    manifest = _run(turn_witness_fake).manifest.model_dump()
    drop = ("suite", "letter_frequencies_version", *_TURNS_MANIFEST)
    clean = {k: v for k, v in manifest.items() if k not in drop}
    Manifest.model_validate(clean)
    for name in _TURNS_MANIFEST:
        with pytest.raises(ValueError, match="go together"):
            Manifest.model_validate({**clean, name: manifest[name]})


def test_a_result_refuses_records_off_its_turns_or_windows() -> None:
    data = _record()
    talk, control = data["records"]
    RunResult.model_validate(data)
    three = {**talk["instance"], "turns": 3, "params": {"forbidden": "abc"}}
    built = {**talk["instance"], "turn": 4}
    for bad in (
        {**talk, "instance": three, "later_turns": talk["later_turns"][:2]},
        {**control, "instance": {**control["instance"], "words": 300}},
        {**control, "length": {**control["length"], "ceiling": 330}},
        {**talk, "later_turns": [
            {**t, "length": {**t["length"], "ceiling": 90}} for t in talk["later_turns"]
        ]},
        {**talk, "instance": built},
    ):  # fmt: skip
        with pytest.raises(ValueError):
            RunResult.model_validate({**data, "records": [bad]})
    bare = {k: v for k, v in data["manifest"].items() if k not in ("suite", *_TURNS_MANIFEST)}
    with pytest.raises(ValueError, match="suite"):
        RunResult.model_validate({**data, "manifest": bare})


# --- the taxonomy ----------------------------------------------------------------------------


def test_every_rule_the_turns_row_can_emit_is_mapped() -> None:
    rules = turns_rules("en")
    assert FORBIDDEN_LETTER in rules
    unmapped = rules - mapped_rules()
    assert not unmapped, f"add to data/failure_classes.toml: {sorted(unmapped)}"


# --- the CLI ---------------------------------------------------------------------------------


def test_a_fake_turns_run_passes_and_says_so(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "turns", "--n", "2", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    output = result.output
    assert "suite=turns turns=4 turn window=80-100 control window=320-352" in output
    assert "answers (each turn and control): instances=10 scored=10 pass@1=1.000" in output
    assert "conversations=2 scored=2 pass@1=1.000 (95% Wilson interval 0.342-1.000)" in output
    for t in range(1, TURNS + 1):
        assert f"turn {t} (80-100 words): scored=2 pass@1=1.000" in output
    assert "retention, later turns pooled: earlier letters per 100 words=0.000" in output
    assert "control (320-352 words): scored=2 pass@1=1.000" in output
    assert "failure classes (answers): none" in output
    loaded = RunResult.load(out)
    assert loaded.manifest.suite == "turns" and len(loaded.records) == 4


def test_the_turns_summary_shows_the_retention_loss(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from denckring_bench import cli as cli_module

    cli_module._summary(_run(forgetful_fake), tmp_path / "result.json")
    out = capsys.readouterr().out
    assert "conversations=1 scored=1 pass@1=0.000" in out
    assert "turn 2 (80-100 words): scored=1 pass@1=0.000" in out
    assert "newest letter per 100 words=0.000" in out
    assert "control (320-352 words): scored=1 pass@1=1.000" in out


@pytest.mark.parametrize(
    ("extra", "hint"),
    [
        (["--compose", "2"], "--compose"),
        (["--fixture-params"], "--fixture-params"),
        (["--level", "medium"], "--level"),
        (["--ladder", "length"], "--ladder"),
        (["--repair-rounds", "1"], "--repair-rounds"),
    ],
)
def test_turns_with_compose_fixtures_a_level_a_ladder_or_repair_is_a_usage_error(
    tmp_path: Path, extra: list[str], hint: str
) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "turns", *extra, "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and hint in result.output and not out.exists()


def test_an_odd_turns_limit_is_a_usage_error(tmp_path: Path) -> None:
    """Ruling R124 at the CLI: a limit counts whole conversation-control pairs."""
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "turns", "--n", "2", "--limit", "3"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 2 and "--limit" in result.output and not out.exists()
    result = CliRunner().invoke(app, [*args[:-1], "4", "--out", str(out)])
    assert result.exit_code == 0, result.output


def test_a_failed_draw_at_plan_time_is_a_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import denckring_bench.lipograms as lipograms_module

    monkeypatch.setattr(lipograms_module, "words_left", lambda letters, lang: 0)
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "turns", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and isinstance(result.exception, SystemExit)
    output = " ".join(result.output.split())
    assert "error: cannot plan --suite turns" in output and "nothing written" in output
    assert not out.exists() and not out.with_name(out.name + ".jsonl").exists()


def test_a_turns_fake_answers_by_the_whole_conversation() -> None:
    """Two conversations can send one prompt that asks for different sets; the fake keys on
    every prompt so far, so a prompt alone misses."""
    fake = ConversationFake({("a",): "A", ("a", "b"): "AB"}, "f")
    first = fake.converse((), "a", params=PARAMS)
    assert fake.converse([first], "b", params=PARAMS).completion.text == "AB"
    with pytest.raises(KeyError):
        fake.converse((), "b", params=PARAMS)
    assert fake.backend == FAKE_BACKEND
    assert isinstance(fake.complete("a", params=PARAMS), Completion)
