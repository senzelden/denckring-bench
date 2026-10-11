"""Repeat sampling (spec D16, ruling R180): `run(..., samples=K)`, its call seeds and records,
units as sample means, the bootstrap interval and the sampling share, and the CLI. No network."""

import json
import random
import re
import statistics
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from test_cli import path_install  # noqa: F401 (a fixture)
from typer.testing import CliRunner

from denckring_bench.api import INT32_SEED_RULE
from denckring_bench.cli import app
from denckring_bench.compare import compare
from denckring_bench.fakes import turn_witness_fake, witness_fake
from denckring_bench.manifest import InstanceRecord, RunResult, conversation_passed, passed
from denckring_bench.mint import Instance
from denckring_bench.models import Backend, Completion, SamplingParams, Turn
from denckring_bench.pooling import IncompatibleRuns, fingerprint, keyed_units, pool
from denckring_bench.positions import positions_rows
from denckring_bench.run import (
    CALL_SEED_RULE,
    CALL_SEED_RULE_SAMPLED,
    FirstAnswersMismatch,
    call_seed,
    call_seed_rule,
    plan_instances,
    run,
)
from denckring_bench.stats import bootstrap_mean_interval, wilson_interval
from denckring_bench.tiers import Row
from denckring_bench.turns import turns_rows
from denckring_bench.vigilance import vigilance_rows

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 11, tzinfo=UTC)
VIGILANCE = vigilance_rows("en")[0]

#: `(call index, history, prompt)` to a replacement answer, or `None` to ask the inner model.
Script = Callable[[int, Sequence[Turn], str], str | None]


class Recorder:
    """`inner` (or `script`'s answer where it gives one), recording each call's prompt, seed and
    history length."""

    def __init__(self, inner: Any, *, id: str | None = None, script: Script | None = None):
        self.inner = inner
        self.id = id or inner.id
        self.backend = inner.backend
        self.script = script
        self.calls: list[tuple[str, int | None, int]] = []

    def complete(
        self, prompt: str, *, params: SamplingParams, seed: int | None = None
    ) -> Completion:
        return self.converse((), prompt, params=params, seed=seed).completion

    def converse(
        self,
        history: Sequence[Turn],
        prompt: str,
        *,
        params: SamplingParams,
        seed: int | None = None,
    ) -> Turn:
        index = len(self.calls)
        self.calls.append((prompt, seed, len(history)))
        text = None if self.script is None else self.script(index, history, prompt)
        if text is None:
            turn: Turn = self.inner.converse(history, prompt, params=params, seed=seed)
            return turn
        completion = Completion(
            text=text,
            stop_reason="end_turn",
            refusal_category=None,
            input_tokens=0,
            output_tokens=0,
            latency_s=0.0,
            model=self.id,
        )
        return Turn(prompt=prompt, completion=completion)


def _failing(calls: set[int]) -> Script:
    """A script answering the calls numbered in `calls` with an unfenced word, which fails."""
    return lambda index, history, prompt: "x" if index in calls else None


def _vigilance(
    samples: int = 1,
    *,
    seed: int = 1,
    limit: int | None = 3,
    script: Script | None = None,
    id: str | None = None,
    **options: Any,
) -> tuple[RunResult, Recorder]:
    plan = plan_instances(VIGILANCE, lang="en", seed=seed, n=1, origin="minted", suite="vigilance")
    model = Recorder(witness_fake(plan), id=id, script=script)
    kwargs: dict[str, Any] = {} if samples == 1 else {"samples": samples}
    result = run(
        VIGILANCE, model, PARAMS, lang="en", seed=seed, n=1, origin="minted", limit=limit,
        excluded=[], clock=lambda: CLOCK, suite="vigilance", **kwargs, **options,
    )  # fmt: skip
    return result, model


# --- the run ---------------------------------------------------------------------------------


def test_a_sampled_run_asks_each_instance_k_times() -> None:
    once, single = _vigilance(limit=2)
    thrice, sampled = _vigilance(3, limit=2)
    assert thrice.manifest.samples == 3 and once.manifest.samples is None
    assert [r.sample for r in thrice.records] == [0, 1, 2, 0, 1, 2]
    assert [r.instance for r in thrice.records] == [
        r.instance for r in once.records for _ in range(3)
    ]
    # Sample 0 keeps the K = 1 run's call seed; samples s > 0 mix in s (R180).
    assert [seed for _, seed, _ in sampled.calls[::3]] == [seed for _, seed, _ in single.calls]
    for record, (_, seed, _) in zip(thrice.records, sampled.calls, strict=True):
        base = call_seed(record.instance)
        assert record.sample is not None
        assert seed == call_seed(record.instance, record.sample)
        expected = (
            base
            if record.sample == 0
            else random.Random(f"sample:{base}:{record.sample}").getrandbits(63)
        )
        assert seed == expected
    # One instance's samples never share a seed (two rows' instances may: one instance seed).
    assert all(len({seed for _, seed, _ in sampled.calls[i : i + 3]}) == 3 for i in (0, 3))


def test_a_k1_run_is_byte_identical_to_one_without_the_option() -> None:
    plain, _ = _vigilance()
    once = run(
        VIGILANCE, witness_fake(plan_instances(
            VIGILANCE, lang="en", seed=1, n=1, origin="minted", suite="vigilance"
        )), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=3, excluded=[],
        clock=lambda: CLOCK, suite="vigilance", samples=1,
    )  # fmt: skip
    plain_json = plain.model_dump_json(indent=2)
    assert once.model_dump_json(indent=2) == plain_json
    data = json.loads(plain_json)
    assert "samples" not in data["manifest"]
    assert all("sample" not in record for record in data["records"])
    assert call_seed(plain.records[0].instance, 0) == call_seed(plain.records[0].instance)


def test_samples_must_be_at_least_one() -> None:
    with pytest.raises(ValueError, match="samples"):
        _vigilance(0)


def test_the_sampled_call_seed_rule_composes_with_the_backends_reduction() -> None:
    # K = 1 keeps every backend's text; K > 1 states the sample mix, then any int32 reduction.
    for name in ("anthropic", "openai", "fake"):
        assert call_seed_rule(Backend(name=name), samples=3) is None
    ollama = Backend(name="ollama", seeded=True)
    assert call_seed_rule(ollama) == call_seed_rule(ollama, samples=1) == CALL_SEED_RULE
    assert call_seed_rule(ollama, samples=2) == CALL_SEED_RULE_SAMPLED
    assert CALL_SEED_RULE_SAMPLED.startswith(CALL_SEED_RULE)
    assert "random.Random('sample:' + seed + ':' + s).getrandbits(63)" in CALL_SEED_RULE_SAMPLED
    for name in ("gemini", "mistral"):
        backend = Backend(name=name, seeded=True)  # type: ignore[arg-type]
        assert call_seed_rule(backend) == CALL_SEED_RULE + INT32_SEED_RULE
        assert call_seed_rule(backend, samples=2) == CALL_SEED_RULE_SAMPLED + INT32_SEED_RULE


def test_a_sampled_turns_run_samples_whole_conversations() -> None:
    rows: list[Row] = turns_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="turns")
    model = Recorder(turn_witness_fake(plan))
    result = run(
        rows, model, PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK, suite="turns", samples=2,
    )  # fmt: skip
    conversation = plan[0]
    assert isinstance(conversation, Instance) and conversation.turns is not None
    turns = conversation.turns
    assert [(r.instance, r.sample) for r in result.records] == [
        (conversation, 0), (conversation, 1), (plan[1], 0), (plan[1], 1),
    ]  # fmt: skip
    # Each sample is its own conversation: its history starts empty, its seed its own.
    for sample in (0, 1):
        calls = model.calls[sample * turns : (sample + 1) * turns]
        assert [h for _, _, h in calls] == list(range(turns))
        assert {s for _, s, _ in calls} == {call_seed(conversation, sample)}
    assert all(len(r.later_turns or []) == turns - 1 for r in result.records[:2])
    [suite] = pool([result])
    verdicts = [conversation_passed(r) for r in result.records[:2]]
    assert suite.units == [sum(verdicts) / 2]
    RunResult.model_validate_json(result.model_dump_json())  # whole pairs in every sample


def test_a_sampled_repair_run_has_a_chain_per_sample() -> None:
    def first_fails(index: int, history: Sequence[Turn], prompt: str) -> str | None:
        return "x" if not history else None

    plan = plan_instances(VIGILANCE, lang="en", seed=1, n=1, origin="minted", suite="vigilance")
    inner = witness_fake(plan)

    class Repairing(Recorder):
        def converse(self, history: Sequence[Turn], prompt: str, **kw: Any) -> Turn:
            # A repair answers the first prompt's witness.
            asked = prompt if not history else history[0].prompt
            turn = super().converse(history, asked, **kw)
            return Turn(prompt=prompt, completion=turn.completion)

    model = Repairing(inner, script=first_fails)
    result = run(
        VIGILANCE, model, PARAMS, lang="en", seed=1, n=1, origin="minted", limit=1,
        excluded=[], clock=lambda: CLOCK, suite="vigilance", samples=2, repair_rounds=1,
    )  # fmt: skip
    assert [r.sample for r in result.records] == [0, 1]
    assert all(len(r.repairs) == 1 for r in result.records)
    assert all(not passed(r.reports, r.length) for r in result.records)
    assert all(passed(r.repairs[0].reports, r.repairs[0].length) for r in result.records)
    seeds = [call_seed(plan[0], s) for s in (0, 1)]
    assert [(s, h) for _, s, h in model.calls] == [
        (seeds[0], 0), (seeds[0], 1), (seeds[1], 0), (seeds[1], 1),
    ]  # fmt: skip


def test_a_sampled_run_replays_its_own_samples_first_answers() -> None:
    def first_fails(index: int, history: Sequence[Turn], prompt: str) -> str | None:
        return "x" if not history else None

    source, _ = _vigilance(2, limit=2, script=first_fails, repair_rounds=1)
    replayed, model = _vigilance(2, limit=2, repair_rounds=1, first_answers=source)
    assert [r.sample for r in replayed.records] == [0, 1, 0, 1]
    assert all(h == 1 for _, _, h in model.calls)  # repairs only
    once, _ = _vigilance(limit=2, script=first_fails, repair_rounds=1)
    with pytest.raises(FirstAnswersMismatch, match="samples"):
        _vigilance(2, limit=2, repair_rounds=1, first_answers=once)


def test_paired_positions_pair_within_a_sample() -> None:
    rows = positions_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="positions")
    results = [
        run(
            rows,
            witness_fake([t for t in plan for _ in range(k)]),
            PARAMS,
            lang="en",
            seed=1,
            n=1,
            origin="minted",
            limit=None,
            excluded=[],
            clock=lambda: CLOCK,
            suite="positions",
            samples=k,
        )  # fmt: skip
        for k in (1, 2)
    ]
    gaps = [r.aggregates.positions.paired_gap for r in results if r.aggregates.positions]
    assert gaps[1].pairs == 2 * gaps[0].pairs > 0


def test_a_record_sample_must_fit_the_runs_samples() -> None:
    once, _ = _vigilance(limit=1)
    stray = once.records[0].model_copy(update={"sample": 0})
    with pytest.raises(ValueError, match="sample"):
        RunResult.model_validate({**once.model_dump(), "records": [stray.model_dump()]})
    twice, _ = _vigilance(2, limit=1)
    bare = twice.records[0].model_copy(update={"sample": None})
    with pytest.raises(ValueError, match="sample"):
        RunResult.model_validate(
            {**twice.model_dump(), "records": [bare.model_dump(), twice.records[1].model_dump()]}
        )


# --- pooling ---------------------------------------------------------------------------------


def test_pooled_units_are_sample_means_with_a_bootstrap_interval() -> None:
    # Calls 2 and 5 fail: the third sample of each of two instances.
    result, _ = _vigilance(3, limit=2, script=_failing({2, 5}))
    [suite] = pool([result])
    assert suite.samples == 3
    assert suite.units == pytest.approx([2 / 3, 2 / 3])
    assert suite.strict == pytest.approx(2 / 3)
    expected = bootstrap_mean_interval({suite.label: suite.units})
    assert expected is not None
    assert (suite.strict_low, suite.strict_high) == expected
    assert (suite.strict_low, suite.strict_high) != wilson_interval(4, 6)
    assert len(suite.unit_keys) == len(suite.unit_rows) == 2


def test_at_k1_units_are_the_verdicts_and_the_interval_wilsons() -> None:
    result, _ = _vigilance(script=_failing({1}))
    [suite] = pool([result])
    assert suite.samples == 1 and suite.sampling_share is None
    assert suite.units == [1.0, 0.0, 1.0]
    assert (suite.strict_low, suite.strict_high) == wilson_interval(2, 3)


@pytest.mark.parametrize(
    ("limit", "failing", "verdicts"),
    [
        # One unit always passing, one passing 1 of 2.
        (2, {3}, [[1, 1], [1, 0]]),
        (3, {3, 4, 5}, [[1, 1], [1, 0], [0, 0]]),
    ],
)
def test_the_sampling_share_is_the_within_unit_variance_over_the_total(
    limit: int, failing: set[int], verdicts: list[list[int]]
) -> None:
    result, _ = _vigilance(2, limit=limit, script=_failing(failing))
    [suite] = pool([result])
    within = statistics.fmean(
        (sum(v) / len(v)) * (1 - sum(v) / len(v)) * len(v) / (len(v) - 1) for v in verdicts
    )
    total = statistics.variance([x for v in verdicts for x in v])
    assert suite.units == pytest.approx([sum(v) / len(v) for v in verdicts])
    assert suite.sampling_share == pytest.approx(within / total)


def test_seeds_at_different_k_refuse_to_pool_but_share_a_fingerprint() -> None:
    once, _ = _vigilance(seed=1)
    thrice, _ = _vigilance(3, seed=2)
    assert fingerprint(once.manifest) == fingerprint(thrice.manifest)
    with pytest.raises(IncompatibleRuns, match="samples"):
        pool([once, thrice])


def test_keyed_units_average_within_one_run_never_across_runs_by_key() -> None:
    # Fixture-like: two seeds' records with one key; each run keeps its own unit.
    result, _ = _vigilance(2, limit=1, script=_failing({1}))
    other = result.model_copy(update={"manifest": result.manifest.model_copy(update={"seed": 9})})
    [suite] = pool([result, other])
    assert suite.units == [0.5, 0.5]
    assert suite.unit_keys[0] == suite.unit_keys[1]
    assert [u for u, _, _ in keyed_units(result.records)] == [0.5]


def test_compare_pairs_sample_means_without_mcnemar() -> None:
    a, _ = _vigilance(2, limit=3, script=_failing({1}), id="a")
    b, _ = _vigilance(2, limit=3, script=_failing({0, 1, 5}), id="b")
    pooled = pool([a, b])
    [c] = compare("a", "b", pooled)
    ua, ub = (next(s for s in pooled if s.model_id == m).units for m in ("a", "b"))
    assert ua == [0.5, 1.0, 1.0] and ub == [0.0, 1.0, 0.5]
    assert c.shared == 3 and c.mcnemar_p is None and c.discordant is None
    assert c.difference == pytest.approx(
        statistics.fmean(x - y for x, y in zip(ua, ub, strict=True))
    )
    assert c.low is not None and c.high is not None


def test_headline_interval_accepts_sample_means() -> None:
    floats = bootstrap_mean_interval({"s": [0.5, 1.0, 0.0], "t": [1.0, 2 / 3]})
    assert floats is not None and 0 <= floats[0] <= floats[1] <= 1
    # At K = 1 the units' values as floats give the bools' interval.
    bools = {"s": [True, False, True], "t": [True, True]}
    as_floats = {k: [float(x) for x in v] for k, v in bools.items()}
    assert bootstrap_mean_interval(bools) == bootstrap_mean_interval(as_floats)


# --- the CLI ---------------------------------------------------------------------------------


def _fake_run(tmp_path: Path, *args: str) -> Path:
    out = tmp_path / f"{len(list(tmp_path.iterdir()))}.json"
    argv = ["run", "--fake", "--seed", "1", *args, "--out", str(out)]
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 0, result.output
    return out


def test_the_cli_runs_k_samples_and_reports_the_sampling_share(tmp_path: Path) -> None:
    sampled = _fake_run(tmp_path, "--level", "medium", "--limit", "4", "--samples", "3")
    result = RunResult.load(sampled)
    assert result.manifest.samples == 3 and len(result.records) == 12
    out = CliRunner().invoke(app, ["report", str(sampled)])
    assert out.exit_code == 0, out.output
    assert re.search(r"units=4 samples=3 sampling share=\d\.\d\d ", out.output), out.output
    single = _fake_run(tmp_path, "--level", "medium", "--limit", "4")
    out = CliRunner().invoke(app, ["report", str(single)])
    assert out.exit_code == 0, out.output
    assert "samples=" not in out.output and "sampling share" not in out.output


def test_the_cli_refuses_zero_samples(tmp_path: Path) -> None:
    argv = ["run", "--fake", "--seed", "1", "--samples", "0", "--out", str(tmp_path / "r.json")]
    assert CliRunner().invoke(app, argv).exit_code == 2


def test_the_planned_line_multiplies_calls_by_k(
    path_install: list[str],  # noqa: F811
    tmp_path: Path,
) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--seed", "1", "--suite", "turns", "--n", "2", "--samples", "2"]
    result = CliRunner().invoke(app, [*args, "--out", str(out), "--allow-unreleased-upstream"])
    assert result.exit_code == 0, result.output
    assert (
        "planned: 4 instances x 2 samples against claude-sonnet-5-5 (20 real API calls)"
        in result.output
    )


def test_unit_sample_mismatch_is_refused() -> None:
    # A sample that is not its instance's (records out of step) cannot be averaged in.
    result, _ = _vigilance(2, limit=2)
    swapped = [result.records[0], result.records[3], result.records[2], result.records[1]]
    records: list[InstanceRecord] = list(swapped)
    with pytest.raises(ValueError, match="sample"):
        keyed_units(records)
