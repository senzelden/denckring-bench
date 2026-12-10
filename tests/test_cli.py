import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anthropic
import denckring
import pytest
from typer.testing import CliRunner

from denckring_bench import cli as cli_module
from denckring_bench import composition as composition_module
from denckring_bench import run as run_module
from denckring_bench.cli import app
from denckring_bench.fakes import PLACEHOLDER, golden_fake
from denckring_bench.manifest import PairedGap, RunResult
from denckring_bench.mint import Instance, from_fixture, mintable_pool
from denckring_bench.models import (
    FAKE_BACKEND,
    AnthropicModel,
    Completion,
    FakeModel,
    SamplingParams,
    Turn,
)
from denckring_bench.prompts import _FENCE_INSTRUCTION, PROMPT_LANGS, render_prompt
from denckring_bench.reasoning import level_of
from denckring_bench.upstream import UpstreamSource
from denckring_bench.witnesses import NoWitness

PARAMS = SamplingParams(max_tokens=64)


def test_version_prints_bench_and_denckring_versions() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert denckring.__version__ in result.output


def test_pool_lists_eligible_ids_and_exclusions_by_reason() -> None:
    result = CliRunner().invoke(app, ["pool"])
    assert result.exit_code == 0
    rows, excluded = mintable_pool("en")
    assert f"eligible: {len(rows)}" in result.output
    assert f"  {rows[0].procedure_id}" in result.output
    assert "[external proof]" in result.output
    assert "tier_b" in result.output
    assert all(e.procedure_id in result.output for e in excluded)


def test_fake_fixture_run_passes_everything_and_exercises_commentary(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    result = CliRunner().invoke(
        app, ["run", "--fake", "--fixture-params", "--seed", "1", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    run = RunResult.load(out)
    assert run.aggregates.pass_at_1 == 1.0
    assert run.aggregates.extraction["fenced"] == run.aggregates.instances > 3
    texts = [r.completion.text for r in run.records if r.completion is not None]
    assert any(t.startswith("```") for t in texts)  # a fence with nothing around it
    assert any(not t.startswith("```") and t.endswith("brief.") for t in texts)  # commentary
    assert run.manifest.seed == 1 and run.manifest.origin == "fixture"
    assert "pass@1=1.000" in result.output and str(out) in result.output
    assert "truncated=0" in result.output


def test_fake_minted_run_with_limit_writes_that_many_records(tmp_path: Path) -> None:
    out = tmp_path / "sub" / "run.json"
    result = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", "--n", "1", "--limit", "5", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    run = RunResult.load(out)
    assert len(run.records) == 5
    assert run.manifest.origin == "minted" and run.manifest.limit == 5
    assert all(r.completion is not None and PLACEHOLDER in r.completion.text for r in run.records)


def test_run_without_seed_is_a_usage_error() -> None:
    result = CliRunner().invoke(app, ["run", "--fake"])
    assert result.exit_code == 2
    assert "--seed" in result.output


@pytest.mark.parametrize("flag", ["--limit", "--n"])
def test_nonpositive_counts_are_usage_errors(flag: str) -> None:
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", flag, "0"])
    assert result.exit_code == 2


def test_default_out_path_names_timestamp_model_and_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "7", "--limit", "1"])
    assert result.exit_code == 0, result.output
    (written,) = (tmp_path / "runs").glob("*.json")
    assert written.name.endswith("-golden-fake-seed7.json")
    assert ":" not in written.name


def test_the_network_guard_fails_a_test_that_forgets_fake() -> None:
    model = AnthropicModel("m", client=anthropic.Anthropic(api_key="not-a-real-key"))
    with pytest.raises(pytest.fail.Exception, match="network"):
        model.complete("p", params=PARAMS)


def test_golden_fake_answers_golden_text_and_wraps_every_third() -> None:
    rows, _ = mintable_pool("en")
    instances = [i for r in rows for i in from_fixture(r.procedure_id, "en")][:6]
    fake = golden_fake(instances)
    answers = [fake.complete(render_prompt(i), params=PARAMS).text for i in instances]
    assert [a.startswith("```") for a in answers] == [True, True, False, True, True, False]
    assert all(a.rstrip().endswith("```") for a in (answers[0], answers[1], answers[3]))


def test_golden_fake_gives_minted_instances_the_placeholder() -> None:
    minted = Instance(
        procedure_id="lipogram", lang="en", params={"forbidden": "e"}, seed=1, origin="minted"
    )
    text = golden_fake([minted]).complete(render_prompt(minted), params=PARAMS).text
    assert text == PLACEHOLDER


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--fake", "--seed", "1", "--lang", "xx"],
        ["run", "--fake", "--seed", "1", "--reasoning", "max"],
        ["pool", "--lang", "xx"],
    ],
)
def test_bad_lang_or_reasoning_is_a_usage_error_not_a_traceback(args: list[str]) -> None:
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "Invalid value" in result.output


def test_run_rejects_installed_languages_without_a_prompt_wrapper(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--lang", "fr", "--limit", "1", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "Phase 1 prompts exist only for" in result.output
    assert not out.exists()


def test_prompt_langs_come_from_the_wrapper_dict() -> None:
    assert set(PROMPT_LANGS) == set(_FENCE_INSTRUCTION)


def test_empty_plan_exits_nonzero_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_module, "mintable_pool", lambda lang, level="easy": ([], []))
    out = tmp_path / "run.json"
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--out", str(out)])
    assert result.exit_code == 1
    assert "plan is empty" in result.output
    assert not out.exists()


def test_a_finished_run_removes_its_journal(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--limit", "2", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert not (tmp_path / "run.json.jsonl").exists()


def test_a_crashed_run_keeps_its_journal_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    real_check = denckring.check

    def check(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 4:  # the provenance probe, then instances 1 and 2; instance 3 crashes
            raise RuntimeError("checker bug")
        return real_check(*args, **kwargs)

    monkeypatch.setattr(run_module, "check", check)
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--limit", "5", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0
    assert isinstance(result.exception, RuntimeError)
    assert not out.exists()
    lines = (tmp_path / "run.json.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 2


def test_a_run_refuses_to_overwrite_an_existing_result(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    out.write_text("an earlier, paid result\n", encoding="utf-8")
    args = ["run", "--fake", "--seed", "1", "--limit", "2", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "exists" in result.output
    assert out.read_text(encoding="utf-8") == "an earlier, paid result\n"
    assert not (tmp_path / "run.json.jsonl").exists()


def test_a_rerun_refuses_to_overwrite_a_crashed_runs_journal(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    journal = tmp_path / "run.json.jsonl"
    journal.write_text("paid completions\n", encoding="utf-8")
    args = ["run", "--fake", "--seed", "1", "--limit", "2", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "exists" in result.output
    assert journal.read_text(encoding="utf-8") == "paid completions\n"
    assert not out.exists()


def test_a_bad_reasoning_level_lists_the_four() -> None:
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--reasoning", "max"])
    assert result.exit_code == 2
    assert "off, low, medium, high" in " ".join(result.output.replace("│", " ").split())


@pytest.mark.parametrize("option", ["--effort", "--think", "--no-think"])
def test_the_old_reasoning_options_are_gone(option: str) -> None:
    args = ["run", "--fake", "--seed", "1", option, *([] if "think" in option else ["high"])]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and "No such option" in result.output


@pytest.mark.parametrize(
    ("level", "effort"), [("low", "low"), ("medium", "medium"), ("high", "high"), ("off", None)]
)
def test_reasoning_is_recorded_and_sets_the_anthropic_effort(
    tmp_path: Path, level: str, effort: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    monkeypatch.setattr(run_module, "upstream_source", lambda: None)
    monkeypatch.setattr(cli_module, "AnthropicModel", _Constructed)
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "1", "--reasoning", level]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    sampling = RunResult.load(out).manifest.sampling
    assert (sampling.reasoning, sampling.effort) == (level, effort)


@pytest.mark.parametrize("level", ["off", "high"])
def test_a_fake_run_records_no_reasoning_level(tmp_path: Path, level: str) -> None:
    # Final review: a fake has no reasoning, so it records none (`level_of` is `None`) and its
    # manifest is shaped as a fake run's made before the scale; `effort` stays as it was.
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--limit", "1", "--reasoning", level]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    manifest = RunResult.load(out).manifest
    assert manifest.sampling.reasoning is None and level_of(manifest) is None
    assert manifest.sampling.effort == (None if level == "off" else level)
    assert "reasoning" not in json.loads(out.read_text(encoding="utf-8"))["manifest"]["sampling"]


def test_effort_defaults_to_an_explicit_high_in_the_manifest(tmp_path: Path) -> None:
    # Ruling R27: the API default is model-dependent, so the manifest states the knob.
    out = tmp_path / "run.json"
    result = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", "--limit", "1", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert RunResult.load(out).manifest.sampling.effort == "high"


def test_n_other_than_1_with_fixture_params_is_a_usage_error(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--fixture-params", "--seed", "1", "--n", "3", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "--n" in result.output
    assert not out.exists()


# --- ruling R26: a live run against an unreleased upstream needs an explicit flag -----------

_PATH_INSTALL = UpstreamSource(
    direct_url={"url": "file:///somewhere/denckring", "dir_info": {"editable": True}},
    git_head="0" * 40,
    dirty=False,
)


class _Constructed:
    """Stands in for `AnthropicModel`: records construction, answers without the network."""

    made: list[str] = []
    backend = FAKE_BACKEND

    def __init__(self, model_id: str, *, reasoning: str = "high") -> None:
        self.id = model_id
        self.reasoning = reasoning
        _Constructed.made.append(model_id)

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
        return FakeModel(lambda p: "x", id=self.id).complete(prompt, params=params)

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        return Turn(prompt=prompt, completion=self.complete(prompt, params=params))


@pytest.fixture
def path_install(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    _Constructed.made = []
    monkeypatch.setattr(cli_module, "upstream_source", lambda: _PATH_INSTALL)
    monkeypatch.setattr(run_module, "upstream_source", lambda: _PATH_INSTALL)
    monkeypatch.setattr(cli_module, "AnthropicModel", _Constructed)
    return _Constructed.made


def test_live_run_refuses_an_unreleased_upstream(path_install: list[str], tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    result = CliRunner().invoke(app, ["run", "--seed", "1", "--limit", "1", "--out", str(out)])
    assert result.exit_code == 2, result.output
    assert "--allow-unreleased-upstream" in result.output
    assert path_install == []
    assert not out.exists()


def test_live_run_accepts_an_unreleased_upstream_when_allowed(
    path_install: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "1", "--out", str(out), "--allow-unreleased-upstream"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert path_install == ["claude-sonnet-5-5"]
    assert RunResult.load(out).manifest.upstream_source == _PATH_INSTALL


def test_live_run_against_a_release_needs_no_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _Constructed.made = []
    monkeypatch.setattr(cli_module, "upstream_source", lambda: None)
    monkeypatch.setattr(run_module, "upstream_source", lambda: None)
    monkeypatch.setattr(cli_module, "AnthropicModel", _Constructed)
    out = tmp_path / "run.json"
    result = CliRunner().invoke(app, ["run", "--seed", "1", "--limit", "1", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert RunResult.load(out).manifest.upstream_source is None


def test_fake_run_needs_no_flag_and_still_records_the_source(
    path_install: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "run.json"
    result = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", "--limit", "1", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert path_install == []
    assert RunResult.load(out).manifest.upstream_source == _PATH_INSTALL


# --- repair rounds (spec D5, ruling R30) ----------------------------------------------------


def test_fake_minted_run_with_repair_rounds_runs_every_chain(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--limit", "4", "--repair-rounds", "2"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    run = RunResult.load(out)
    agg = run.aggregates
    assert run.manifest.repair_rounds == 2
    assert agg.repair_at_k[0] == agg.pass_at_1
    assert agg.repair_at_k == sorted(agg.repair_at_k) and len(agg.repair_at_k) == 3
    for record in run.records:
        unsatisfied = record.report is not None and not record.report.satisfied
        assert len(record.repairs) == (2 if unsatisfied else 0)  # the fake never improves
        assert all(
            a.completion is not None and a.completion.text == PLACEHOLDER for a in record.repairs
        )
    assert agg.repairs == sum(len(r.repairs) for r in run.records) > 0
    for k, rate in enumerate(agg.repair_at_k):
        assert f"repair@{k}={rate:.3f}" in result.output


def test_fake_fixture_run_with_repair_rounds_needs_no_repair(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--fixture-params", "--seed", "1", "--repair-rounds", "2"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    run = RunResult.load(out)
    assert run.aggregates.repairs == 0
    assert run.aggregates.repair_at_k == [1.0, 1.0, 1.0]
    assert "pass@1=1.000" in result.output


def test_summary_mentions_repair_only_when_rounds_were_allowed(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    result = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", "--limit", "2", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "repair@" not in result.output
    assert RunResult.load(out).manifest.repair_rounds == 0


def test_negative_repair_rounds_are_a_usage_error() -> None:
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--repair-rounds", "-1"])
    assert result.exit_code == 2


def test_a_live_run_with_repair_rounds_states_the_most_calls_it_may_make(
    path_install: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--limit", "3", "--repair-rounds", "2", "--out", str(out)]
    result = CliRunner().invoke(app, [*args, "--allow-unreleased-upstream"])
    assert result.exit_code == 0, result.output
    assert "(3 to 9 real API calls)" in result.output


def test_the_network_guard_also_covers_conversations() -> None:
    model = AnthropicModel("m", client=anthropic.Anthropic(api_key="not-a-real-key"))
    with pytest.raises(pytest.fail.Exception, match="network"):
        model.converse((), "p", params=PARAMS)


# --- levels (plan 2026-09-30, Task C) -------------------------------------------------------


@pytest.mark.parametrize("level", ["medium", "hard"])
def test_a_fake_run_above_easy_uses_witnesses_and_misses_some_floors(
    level: str, tmp_path: Path
) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--level", level, "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    run = RunResult.load(out)
    assert run.manifest.level == level and run.manifest.model_id == "witness-fake"
    lengths = run.aggregates.by_length
    assert lengths["met"].scored > 0 and lengths["missed"].scored > 0
    assert f"level={level}" in result.output and "length met rate=" in result.output
    classes = run.aggregates.failure_classes
    assert classes["length"] > 0
    assert f"failure classes: {' '.join(f'{k}={n}' for k, n in classes.items())}" in result.output


def test_the_summary_splits_shapes_and_names_failure_classes_at_every_level(
    tmp_path: Path,
) -> None:
    out = tmp_path / "run.json"
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--out", str(out)])
    assert result.exit_code == 0, result.output
    agg = RunResult.load(out).aggregates
    assert set(agg.by_shape) == {"open", "shaped"} and agg.failure_classes
    assert "pass@1 by shape (scored/pass@1): " in result.output
    for key, b in agg.by_shape.items():
        assert f"{key}={b.scored}/" in result.output
    classes = " ".join(f"{k}={n}" for k, n in agg.failure_classes.items())
    assert f"failure classes: {classes}" in result.output


def test_an_easy_fake_run_is_still_the_golden_fake(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    result = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", "--limit", "2", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    run = RunResult.load(out)
    assert (run.manifest.level, run.manifest.model_id) == ("easy", "golden-fake")
    assert "length met rate" not in result.output


def test_a_bad_level_or_a_fixture_run_above_easy_is_a_usage_error(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    bad = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--level", "extreme"])
    assert bad.exit_code == 2 and "--level" in bad.output
    args = [
        "run",
        "--fake",
        "--fixture-params",
        "--seed",
        "1",
        "--level",
        "hard",
        "--out",
        str(out),
    ]
    fixture = CliRunner().invoke(app, args)
    assert fixture.exit_code == 2 and "--level" in fixture.output
    assert not out.exists()


# --- composites (spec D8, plan 2026-10-01 Task K2) -------------------------------------------


@pytest.mark.parametrize(("k", "level"), [(2, "easy"), (3, "hard")])
def test_a_fake_composite_run_passes_every_composite(k: int, level: str, tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--compose", str(k), "--level", level]
    result = CliRunner().invoke(app, [*args, "--limit", "6", "--out", str(out)])
    assert result.exit_code == 0, result.output
    run = RunResult.load(out)
    assert (run.manifest.compose, run.manifest.model_id) == (k, "witness-fake")
    composite = run.aggregates.composite
    assert composite is not None and run.aggregates.pass_at_1 == 1.0
    assert f"compose={k} joint pass@1=1.000 mean component pass rate=1.000" in result.output
    assert f"redraws={composite.redraws}" in result.output
    assert "component pass@1 by row (scored/pass@1): " in result.output


def test_a_single_row_summary_says_nothing_of_composites(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--compose", "1", "--limit", "2", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "compose=" not in result.output and RunResult.load(out).manifest.compose is None


@pytest.mark.parametrize("k", ["0", "4"])
def test_compose_outside_1_to_3_is_a_usage_error(k: str) -> None:
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--compose", k])
    assert result.exit_code == 2 and "--compose" in result.output


def test_a_fixture_run_does_not_compose(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--fixture-params", "--seed", "1", "--compose", "2"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 2 and "--compose" in result.output and not out.exists()


def test_compose_combines_with_repair_rounds(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--compose", "2", "--level", "medium"]
    result = CliRunner().invoke(
        app, [*args, "--repair-rounds", "1", "--limit", "3", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    run = RunResult.load(out)
    assert (run.manifest.compose, run.manifest.level, run.manifest.repair_rounds) == (
        2,
        "medium",
        1,
    )


def test_a_plan_that_cannot_compose_is_a_clean_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def never(parts: Sequence[Instance]) -> tuple[tuple[Instance, ...], str]:
        raise NoWitness("scripted")

    monkeypatch.setattr(composition_module, "compose", never)
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--compose", "2", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, result.output  # an uncaught exception exits 1
    assert "error: cannot plan --compose 2" in result.output and "Traceback" not in result.output
    assert not out.exists()


def test_a_live_turns_run_counts_a_call_per_turn(path_install: list[str], tmp_path: Path) -> None:
    """Spec D11 §5: a conversation is one call per turn, its control one more."""
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--suite", "turns", "--n", "2", "--out", str(out)]
    result = CliRunner().invoke(app, [*args, "--allow-unreleased-upstream"])
    assert result.exit_code == 0, result.output
    assert "planned: 4 instances against claude-sonnet-5-5 (10 real API calls)" in result.output


# --- summaries alike across suites (final review M7) -----------------------------------------

#: One small fake run per suite and ladder, and the flags that make it.
SUITE_RUNS: dict[str, list[str]] = {
    "constraints-easy": ["--limit", "4"],
    "constraints-medium": ["--level", "medium", "--limit", "4"],
    "transforms": ["--suite", "transforms", "--limit", "2"],
    "lipograms-size": ["--suite", "lipograms"],
    "lipograms-length": ["--suite", "lipograms", "--ladder", "length"],
    "chronogram": ["--suite", "chronogram"],
    "vigilance": ["--suite", "vigilance"],
    "turns": ["--suite", "turns"],
    "positions": ["--suite", "positions"],
}


def _fake_summary(tmp_path: Path, args: list[str]) -> tuple[str, RunResult]:
    out = tmp_path / "r.json"
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", *args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    return result.output, RunResult.load(out)


@pytest.mark.parametrize("name", sorted(SUITE_RUNS))
def test_the_length_met_line_prints_wherever_a_length_is_graded(tmp_path: Path, name: str) -> None:
    """The checker-against-length line prints exactly when some answer was graded against a
    floor or window, so a length failure and a checker failure read apart in every suite."""
    output, result = _fake_summary(tmp_path, SUITE_RUNS[name])
    graded = any(r.length is not None for r in result.records)
    assert ("length met rate=" in output) == graded


def test_a_vigilance_letter_row_prints_its_letter_metrics_intervals(tmp_path: Path) -> None:
    output, result = _fake_summary(tmp_path, SUITE_RUNS["vigilance"])
    parts = result.aggregates.vigilance
    assert parts is not None
    lines = {line.split()[1]: line for line in output.splitlines() if line.startswith("row ")}
    letter_rows = [name for name, row in parts.by_row.items() if row.letter_avoidance]
    assert letter_rows
    for name in letter_rows:
        letters = parts.by_row[name].letter_avoidance
        assert letters is not None
        pct = cli_module._pct
        hits = f"({pct(letters.hits_per_100_words_low)}-{pct(letters.hits_per_100_words_high)};"
        ratio = f"({pct(letters.avoidance_ratio_low)}-{pct(letters.avoidance_ratio_high)})"
        assert hits in lines[name] and ratio in lines[name]


@pytest.mark.parametrize(
    ("p", "shown"), [(0.0002, "0.0002"), (0.0123456, "0.0123"), (0.5, "0.5"), (1.0, "1")]
)
def test_a_small_mcnemar_p_never_prints_as_zero(p: float, shown: str) -> None:
    gap = PairedGap(
        pairs=20, acrostic_pass_at_1=0.9, telestich_pass_at_1=0.1, pass_at_1_gap=0.8,
        score_at_1_gap=0.5, only_acrostic_passed=16, only_telestich_passed=0, mcnemar_p=p,
    )  # fmt: skip
    assert f"McNemar exact p={shown}" in cli_module._gap(gap)


def test_run_help_names_every_paid_provider() -> None:
    result = CliRunner().invoke(app, ["run", "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.replace("│", " ").split())
    assert "spends API money (Anthropic, OpenAI, Gemini, Mistral)" in text
