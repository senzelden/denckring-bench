"""Replayed first answers (spec D11 §4, ruling R116): repairs in any feedback mode over the same
saved round 0. FakeModel only, no network."""

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from anthropic.types import TextBlock
from typer.testing import CliRunner

from denckring_bench.chronograms import chronogram_rows
from denckring_bench.cli import app
from denckring_bench.composition import Task
from denckring_bench.fakes import (
    LocatingFake,
    locating_fake,
    misplaced_fake,
    overshoot_fake,
    stray_letter,
    stray_letter_fake,
    witness_fake,
)
from denckring_bench.lipograms import lipogram_rows
from denckring_bench.lipograms import witness as lipogram_witness
from denckring_bench.manifest import Manifest, RunResult, records_digest
from denckring_bench.mint import Instance
from denckring_bench.models import (
    ANTHROPIC_BACKEND,
    FAKE_BACKEND,
    Backend,
    Completion,
    FakeModel,
    ModelCallError,
    OllamaInfo,
    SamplingParams,
    Turn,
    replay_turn,
)
from denckring_bench.openai_backend import text_replay
from denckring_bench.positions import positions_rows
from denckring_bench.prompts import FEEDBACK_MODES, is_feedback, render_prompt, turn_placeholder
from denckring_bench.run import (
    REPLAY_MAY_DIFFER,
    FirstAnswersMismatch,
    plan_instances,
    replay_mismatch,
    run,
)
from denckring_bench.templates import Suite
from denckring_bench.tiers import Row
from denckring_bench.upstream import UpstreamSource
from denckring_bench.vigilance import vigilance_rows

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 3, tzinfo=UTC)
N = 2


def _rows() -> list[Row]:
    return lipogram_rows("en")[0]


def _plan() -> list[Instance]:
    plan = plan_instances(_rows(), lang="en", seed=1, n=N, origin="minted", suite="lipograms")
    assert all(isinstance(i, Instance) for i in plan)
    return list(plan)


def _mixed_first(plan: Sequence[Task]) -> FakeModel:
    """Every other instance answered with its witness (passes), the rest with a stray letter."""
    answers = {}
    for index, task in enumerate(plan):
        assert isinstance(task, Instance)
        text = lipogram_witness(task) if index % 2 else stray_letter(task)
        answers[render_prompt(task)] = f"```\n{text}\n```"
    return FakeModel(answers.__getitem__, id="locating-fake")


def _never(prompt: str) -> str:
    raise AssertionError(f"a replayed round 0 called the model: {prompt[:40]!r}")


def _run(model: Any, **options: Any) -> RunResult:
    settings: dict[str, Any] = dict(
        lang="en", seed=1, n=N, origin="minted", limit=None, excluded=[], clock=lambda: CLOCK,
        suite="lipograms",
    )  # fmt: skip
    params = options.pop("params", PARAMS)
    return run(_rows(), model, params, **{**settings, **options})


def _saved(result: RunResult, tmp_path: Path, name: str = "source.json") -> RunResult:
    path = tmp_path / name
    result.write(path)
    return RunResult.load(path)


@pytest.fixture
def source(tmp_path: Path) -> RunResult:
    """A single-turn run whose answers half pass, saved and loaded back."""
    return _saved(_run(LocatingFake(_mixed_first(_plan()))), tmp_path)


def test_three_modes_over_the_same_first_answers_share_round_0_and_differ_after(
    source: RunResult,
) -> None:
    curves = {}
    for mode in FEEDBACK_MODES:
        result = _run(
            LocatingFake(FakeModel(_never)), repair_rounds=2, feedback=mode, first_answers=source
        )
        curves[mode] = result.aggregates.repair_at_k
        for ours, theirs in zip(result.records, source.records, strict=True):
            assert (ours.instance, ours.prompt, ours.completion, ours.extraction) == (
                theirs.instance,
                theirs.prompt,
                theirs.completion,
                theirs.extraction,
            )
            assert (ours.report, ours.length) == (theirs.report, theirs.length)  # re-graded
        replay = result.manifest.first_answers_from
        assert replay is not None
        assert (replay.model_id, replay.started_at, replay.records_sha256, replay.thinking) == (
            source.manifest.model_id,
            source.manifest.started_at,
            records_digest(source.records),
            None,
        )
    first = source.aggregates.pass_at_1
    assert first == 0.5
    assert {curve[0] for curve in curves.values()} == {first}
    assert curves == {"located": [0.5, 1.0, 1.0], "count": [0.5] * 3, "blind": [0.5] * 3}


def test_a_located_replay_of_a_located_run_reproduces_its_repairs(tmp_path: Path) -> None:
    """Fidelity: replaying a repair run's own first answers in its own mode gives the same
    chains, prompts and answers, and the same aggregates."""
    live = _saved(_run(locating_fake(_plan()), repair_rounds=2), tmp_path)
    replayed = _run(LocatingFake(FakeModel(_never)), repair_rounds=2, first_answers=live)
    assert replayed.records == live.records
    assert replayed.aggregates == live.aggregates


def test_a_failed_first_call_is_replayed_as_the_same_error(tmp_path: Path) -> None:
    plan = _plan()
    first = render_prompt(plan[0])
    answers = _mixed_first(plan)

    def respond(prompt: str) -> str:
        if prompt == first:
            raise ModelCallError("down")
        return answers.complete(prompt, params=PARAMS).text

    saved = _saved(_run(LocatingFake(FakeModel(respond, id="locating-fake"))), tmp_path)
    assert saved.records[0].error == "ModelCallError: down"
    replayed = _run(LocatingFake(FakeModel(_never)), repair_rounds=1, first_answers=saved)
    record = replayed.records[0]
    assert (record.completion, record.error, record.repairs) == (None, "ModelCallError: down", [])


# --- preconditions, all checked before any call ------------------------------------------------


def _manifest_change(source: RunResult, **change: Any) -> RunResult:
    return source.model_copy(update={"manifest": source.manifest.model_copy(update=change)})


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"model_id": "another-model"}, "model_id"),
        ({"seed": 2}, "seed"),
        ({"sampling": SamplingParams(max_tokens=65)}, "sampling"),
        ({"lipogram_template_version": "0"}, "lipogram_template_version"),
        ({"backend": Backend(name="anthropic")}, "backend"),
    ],
)
def test_a_saved_run_with_other_settings_is_refused_before_any_call(
    source: RunResult, tmp_path: Path, change: dict[str, Any], field: str
) -> None:
    journal = tmp_path / "run.jsonl"
    with pytest.raises(FirstAnswersMismatch, match=field):
        _run(
            LocatingFake(FakeModel(_never)),
            repair_rounds=1,
            first_answers=_manifest_change(source, **change),
            journal=journal,
        )
    assert not journal.exists()


#: A manifest field set to this differs from every real value.
CHANGED = {"changed": "by the test"}


@pytest.mark.parametrize(
    "field", sorted(set(Manifest.model_fields) - REPLAY_MAY_DIFFER), ids=lambda f: f
)
def test_every_field_outside_the_allowed_set_refuses_when_changed(
    source: RunResult, field: str
) -> None:
    """Review M2: the rule, not a sample. A new manifest field must match unless it is added to
    `REPLAY_MAY_DIFFER` on purpose."""
    ours = source.manifest.model_dump(mode="json")
    assert replay_mismatch(ours, ours) == []
    assert replay_mismatch(ours, {**ours, field: CHANGED}) == [field]
    assert replay_mismatch({k: v for k, v in ours.items() if k != field}, {**ours, field: CHANGED})


def test_the_allowed_set_names_manifest_fields_only_and_not_the_grading_ones() -> None:
    assert set(Manifest.model_fields) >= REPLAY_MAY_DIFFER
    assert not {"denckring_provenance", "upstream_source"} & REPLAY_MAY_DIFFER  # ruling R117
    for field in REPLAY_MAY_DIFFER:
        assert replay_mismatch({field: 1}, {field: 2}) == []


def test_a_saved_run_graded_under_other_provenance_is_refused(source: RunResult) -> None:
    """Ruling R117: round 0 is graded afresh, so a source graded by another denckring release,
    pack or data must not be replayed."""
    provenance = dict(source.manifest.denckring_provenance or {})
    provenance["denckring"] = "0.0.0"
    with pytest.raises(FirstAnswersMismatch, match="denckring_provenance"):
        _run(
            LocatingFake(FakeModel(_never)),
            repair_rounds=1,
            first_answers=_manifest_change(source, denckring_provenance=provenance),
        )


def test_a_saved_run_of_another_suite_is_refused(tmp_path: Path) -> None:
    from denckring_bench.vigilance import vigilance_rows

    rows = vigilance_rows("en")[0][:1]
    vigilance = run(
        rows, FakeModel(lambda p: "```\nx\n```", id="locating-fake"), PARAMS, lang="en", seed=1,
        n=1, origin="minted", limit=None, excluded=[], suite="vigilance",
    )  # fmt: skip
    with pytest.raises(FirstAnswersMismatch, match="suite"):
        _run(LocatingFake(FakeModel(_never)), repair_rounds=1, first_answers=vigilance)


def test_a_saved_run_with_too_few_records_or_another_prompt_is_refused(
    source: RunResult,
) -> None:
    short = _run(LocatingFake(_mixed_first(_plan())), limit=3)
    with pytest.raises(FirstAnswersMismatch, match="has 3 records"):
        _run(LocatingFake(FakeModel(_never)), repair_rounds=1, first_answers=short)
    # A shorter replay of a longer source is fine: `limit` may differ.
    limited = _run(LocatingFake(FakeModel(_never)), repair_rounds=1, first_answers=source, limit=2)
    assert len(limited.records) == 2
    records = list(source.records)
    records[1] = records[1].model_copy(update={"prompt": records[1].prompt + " "})
    edited = source.model_copy(update={"records": records})
    with pytest.raises(FirstAnswersMismatch, match="record 1"):
        _run(LocatingFake(FakeModel(_never)), repair_rounds=1, first_answers=edited)


def test_a_replay_needs_repair_rounds(source: RunResult) -> None:
    with pytest.raises(ValueError, match="need repair rounds"):
        _run(LocatingFake(FakeModel(_never)), first_answers=source)


def test_the_manifest_key_is_omitted_when_unset_and_needs_repair_rounds(
    source: RunResult,
) -> None:
    assert "first_answers_from" not in json.loads(source.manifest.model_dump_json())
    replayed = _run(LocatingFake(FakeModel(_never)), repair_rounds=1, first_answers=source)
    data = json.loads(replayed.manifest.model_dump_json())
    assert set(data["first_answers_from"]) == {"model_id", "started_at", "records_sha256"}
    with pytest.raises(ValueError, match="need repair rounds"):
        Manifest.model_validate({**data, "repair_rounds": 0, "feedback_template_version": None})


# --- each backend's replay turn ----------------------------------------------------------------

COMPLETION = Completion(
    text="```\nsaved answer\n```", stop_reason="end_turn", refusal_category=None,
    input_tokens=7, output_tokens=9, latency_s=1.5, model="m",
)  # fmt: skip


def test_each_backend_replays_a_saved_answer_its_own_way() -> None:
    anthropic = replay_turn(ANTHROPIC_BACKEND, "p", COMPLETION)
    assert anthropic.replay == [TextBlock(type="text", text=COMPLETION.text)]
    info = OllamaInfo.model_construct(model="local")
    ollama = replay_turn(Backend(name="ollama", seeded=True, ollama=info), "p", COMPLETION)
    assert getattr(ollama.replay, "content", None) == COMPLETION.text
    fake = replay_turn(FAKE_BACKEND, "p", COMPLETION)
    assert fake.replay is None
    for turn in (anthropic, ollama, fake):
        assert (turn.prompt, turn.completion) == ("p", COMPLETION)


class _AnthropicShaped:
    """A fake on the Anthropic backend that records the history each repair call is sent."""

    backend = ANTHROPIC_BACKEND

    def __init__(self, first: FakeModel) -> None:
        self.id = "anthropic-shaped"
        self._first = first
        self.histories: list[Sequence[Turn]] = []

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
        return self._first.complete(prompt, params=params)

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        self.histories.append(history)
        if is_feedback(prompt):
            return Turn(prompt, self._first.complete("```\nstill wrong\n```", params=params))
        return Turn(prompt, self._first.complete(prompt, params=params), replay=["blocks"])


def test_an_anthropic_replay_records_its_thinking_dropped_and_sends_text_only(
    tmp_path: Path,
) -> None:
    def answers(prompt: str) -> str:
        return prompt if prompt.startswith("```") else "```\nA plain little text.\n```"

    saved = _saved(_run(_AnthropicShaped(FakeModel(answers))), tmp_path)
    model = _AnthropicShaped(FakeModel(answers))
    replayed = _run(model, repair_rounds=1, first_answers=saved, limit=2)
    replay = replayed.manifest.first_answers_from
    assert replay is not None and replay.thinking == "dropped"
    assert "thinking" in json.loads(replayed.manifest.model_dump_json())["first_answers_from"]
    assert len(model.histories) == 2  # repairs only: no round-0 call
    for history in model.histories:
        (first,) = history
        assert first.replay == [TextBlock(type="text", text=first.completion.text)]


class _OpenAIShaped(_AnthropicShaped):
    backend = Backend(name="openai", reasoning_sent="effort=high")


def test_an_openai_replay_drops_thinking_and_sends_an_empty_answer_as_the_placeholder(
    tmp_path: Path,
) -> None:
    # An API backend (R172): the saved answer goes back as its text alone, and one with no text
    # as the turn placeholder (R125, R135), as on Anthropic.
    def answers(prompt: str) -> str:
        return prompt if prompt.startswith("```") else ""

    saved = _saved(_run(_OpenAIShaped(FakeModel(answers))), tmp_path)
    model = _OpenAIShaped(FakeModel(answers))
    replayed = _run(model, repair_rounds=1, first_answers=saved, limit=2)
    replay = replayed.manifest.first_answers_from
    assert replay is not None and replay.thinking == "dropped"
    assert len(model.histories) == 2
    for history in model.histories:
        (first,) = history
        assert first.completion.text == ""
        assert first.replay == text_replay(turn_placeholder("en"))


# --- the CLI ---------------------------------------------------------------------------------


def _cli(*args: str) -> Any:
    return CliRunner().invoke(app, ["run", "--fake", "--suite", "lipograms", *args])


def test_cli_replays_first_answers_in_another_mode(tmp_path: Path) -> None:
    src = tmp_path / "source.json"
    assert _cli("--seed", "1", "--out", str(src)).exit_code == 0
    out = tmp_path / "replay.json"
    result = _cli(
        "--seed", "1", "--repair-rounds", "1", "--feedback", "count",
        "--first-answers", str(src), "--out", str(out),
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    replayed = RunResult.load(out)
    assert replayed.manifest.first_answers_from is not None
    assert replayed.manifest.feedback_mode == "count"
    assert [r.completion for r in replayed.records] == [
        r.completion for r in RunResult.load(src).records
    ]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--seed", "2", "--repair-rounds", "1"], "differs from this one in seed"),
        (["--seed", "1"], "needs --repair-rounds"),
    ],
)
def test_cli_refuses_a_replay_that_does_not_fit(
    tmp_path: Path, args: list[str], message: str
) -> None:
    src = tmp_path / "source.json"
    assert _cli("--seed", "1", "--out", str(src)).exit_code == 0
    out = tmp_path / "replay.json"
    result = _cli(*args, "--first-answers", str(src), "--out", str(out))
    assert result.exit_code == 2
    assert message in result.output
    assert not out.exists() and not out.with_name(out.name + ".jsonl").exists()


# --- every suite with repair, not only lipograms (final review M8) ----------------------------

#: Each suite replay covers: its rows, the fake its answers fail with, and its own aggregate.
SUITES: dict[Suite, tuple[Callable[[], list[Row]], Callable[[Sequence[Task]], FakeModel], str]] = {
    "positions": (lambda: positions_rows("en")[0], misplaced_fake, "positions"),
    "vigilance": (lambda: vigilance_rows("en")[0], stray_letter_fake, "vigilance"),
    "chronogram": (lambda: chronogram_rows("en")[0], overshoot_fake, "chronogram"),
}


def _suite_run(suite: Suite, model: Any, **options: Any) -> RunResult:
    rows, _, _ = SUITES[suite]
    settings: dict[str, Any] = dict(
        lang="en", seed=1, n=2, origin="minted", limit=None, excluded=[], clock=lambda: CLOCK,
        suite=suite,
    )  # fmt: skip
    return run(rows(), model, PARAMS, **{**settings, **options})


def _suite_source(suite: Suite, tmp_path: Path) -> RunResult:
    """A single-turn run of `suite` whose every third answer fails, saved and loaded back."""
    rows, failing, _ = SUITES[suite]
    plan = plan_instances(rows(), lang="en", seed=1, n=2, origin="minted", suite=suite)
    passing, broken = witness_fake(plan), failing(plan)
    answers = {
        render_prompt(task): (broken if index % 3 == 1 else passing)
        .complete(render_prompt(task), params=PARAMS)
        .text
        for index, task in enumerate(plan)
    }
    return _saved(_suite_run(suite, FakeModel(answers.__getitem__, id="mixed")), tmp_path)


def _repairs_only(prompt: str) -> str:
    if not is_feedback(prompt):
        raise AssertionError(f"a replayed round 0 called the model: {prompt[:40]!r}")
    return "```\nstill wrong\n```"


@pytest.mark.parametrize("suite", sorted(SUITES))
def test_a_replay_reuses_every_first_answer_verbatim_and_regrades_it(
    suite: Suite, tmp_path: Path
) -> None:
    """Ruling R116 in every suite with repair: round 0 is the source's answers, copied
    unchanged and graded afresh to the same verdicts, so the suite's own round-0 aggregates
    (the paired gap, the letter metrics, the distance) are the source's."""
    source = _suite_source(suite, tmp_path)
    first = source.aggregates.pass_at_1
    assert first is not None and 0 < first < 1
    model = FakeModel(_repairs_only, id="mixed")
    for mode in FEEDBACK_MODES:
        replayed = _suite_run(suite, model, repair_rounds=1, feedback=mode, first_answers=source)
        assert len(replayed.records) == len(source.records)
        for ours, theirs in zip(replayed.records, source.records, strict=True):
            assert (ours.instance, ours.prompt, ours.completion, ours.extraction) == (
                theirs.instance,
                theirs.prompt,
                theirs.completion,
                theirs.extraction,
            )
            assert (ours.report, ours.length) == (theirs.report, theirs.length)
        own = SUITES[suite][2]
        assert getattr(replayed.aggregates, own) == getattr(source.aggregates, own)
        assert replayed.aggregates.repair_at_k[0] == source.aggregates.pass_at_1


@pytest.mark.parametrize("suite", sorted(SUITES))
@pytest.mark.parametrize("field", ["denckring_provenance", "upstream_source"])
def test_a_replay_needs_the_sources_checker_in_every_suite(
    suite: Suite, field: str, tmp_path: Path
) -> None:
    """Ruling R117 in every suite with repair: another checker would grade round 0 anew."""
    source = _suite_source(suite, tmp_path)
    other = (
        {**(source.manifest.denckring_provenance or {}), "denckring": "0.0.0"}
        if field == "denckring_provenance"
        else UpstreamSource(direct_url={"url": "file:///elsewhere"}, git_head="0" * 40, dirty=True)
    )
    journal = tmp_path / "run.jsonl"
    with pytest.raises(FirstAnswersMismatch, match=field):
        _suite_run(
            suite,
            FakeModel(_repairs_only, id="mixed"),
            repair_rounds=1,
            first_answers=_manifest_change(source, **{field: other}),
            journal=journal,
        )
    assert not journal.exists()


# --- a source made before the reasoning scale (final review) ----------------------------------


class _SonnetShaped(_AnthropicShaped):
    """An Anthropic-backend fake whose backend records what a run at `reasoning` sends."""

    def __init__(self, first: FakeModel, backend: Backend) -> None:
        super().__init__(first)
        self.backend = backend


def _at(level: str) -> tuple[SamplingParams, Backend]:
    """The sampling and backend a run at `--reasoning level` records on Anthropic (R167)."""
    params = SamplingParams(max_tokens=64, effort=level, reasoning=level)  # type: ignore[arg-type]
    return params, Backend(name="anthropic", reasoning_sent=f"effort={level}")


def test_a_pre_scale_sonnet_source_replays_at_the_level_it_derives(tmp_path: Path) -> None:
    """D11 §4 with R168: a source recorded as `effort: high` with no reasoning fields is at level
    high (`reasoning.level_of`), so it gives a run at `--reasoning high` its first answers and
    is refused, naming the level, for `--reasoning low`."""

    def answers(prompt: str) -> str:
        return prompt if prompt.startswith("```") else "```\nA plain little text.\n```"

    old = _run(
        _SonnetShaped(FakeModel(answers), Backend(name="anthropic")),
        params=SamplingParams(max_tokens=64, effort="high"),
    )
    saved = _saved(old, tmp_path)
    data = json.loads(saved.manifest.model_dump_json())
    assert data["sampling"] == {"max_tokens": 64, "effort": "high"}
    assert data["backend"] == {"name": "anthropic", "seeded": False, "ollama": None}
    params, backend = _at("high")
    model = _SonnetShaped(FakeModel(answers), backend)
    replayed = _run(model, params=params, repair_rounds=1, first_answers=saved, limit=2)
    assert len(model.histories) == 2  # repairs only
    assert replayed.manifest.sampling.reasoning == "high"
    params, backend = _at("low")
    with pytest.raises(FirstAnswersMismatch, match="reasoning level high, this run low"):
        _run(
            _SonnetShaped(FakeModel(_never), backend),
            params=params,
            repair_rounds=1,
            first_answers=saved,
        )
