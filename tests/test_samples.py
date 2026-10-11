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

from denckring_bench import headline
from denckring_bench.api import INT32_SEED_RULE
from denckring_bench.cli import app
from denckring_bench.compare import compare
from denckring_bench.fakes import turn_witness_fake, witness_fake
from denckring_bench.letters import (
    _scaled,
    _wider,
    expected_hits,
    forbidden_hits,
    letters_read,
)
from denckring_bench.lipograms import lipogram_rows
from denckring_bench.lipograms import witness as lipogram_witness
from denckring_bench.manifest import (
    Aggregates,
    InstanceRecord,
    RunResult,
    _clusters,
    conversation_passed,
    passed,
)
from denckring_bench.mint import Instance
from denckring_bench.models import Backend, Completion, SamplingParams, Turn
from denckring_bench.pooling import (
    IncompatibleRuns,
    fingerprint,
    keyed_units,
    pool,
    sampling_share,
)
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
from denckring_bench.stats import (
    bootstrap_mean_interval,
    poisson_interval,
    ratio_interval,
    wilson_interval,
)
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
    mixed = "random.Random('sample:' + the call seed above + ':' + s).getrandbits(63)"
    assert (
        CALL_SEED_RULE + ("; with --samples K, sample s > 0 of an instance is seeded with " + mixed)
        == CALL_SEED_RULE_SAMPLED
    )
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


def test_pooled_units_are_sample_means_with_a_fractional_wilson_interval() -> None:
    # Calls 2 and 5 fail: the third sample of each of two instances.
    result, _ = _vigilance(3, limit=2, script=_failing({2, 5}))
    [suite] = pool([result])
    assert suite.samples == 3
    assert suite.units == pytest.approx([2 / 3, 2 / 3])
    assert suite.strict == pytest.approx(2 / 3)
    # Fix round 2 (the user's ruling): Wilson over the units, sum(units) successes.
    assert (suite.strict_low, suite.strict_high) == wilson_interval(sum(suite.units), 2)
    assert (suite.strict_low, suite.strict_high) != wilson_interval(4, 6)
    assert len(suite.unit_keys) == len(suite.unit_rows) == 2


def test_an_all_pass_k3_suite_has_wilsons_interval_not_a_point() -> None:
    result, _ = _vigilance(3, limit=5)
    [suite] = pool([result])
    assert suite.units == [1.0] * 5
    assert (suite.strict_low, suite.strict_high) == wilson_interval(5, 5)
    assert suite.strict_low is not None and suite.strict_low < 1.0 == suite.strict_high


def test_an_all_pass_k3_subject_does_not_separate_on_a_zero_width_interval() -> None:
    # Every unit of `b` passes 2 of 3: a bootstrap gave both suites a point, (1, 1) and
    # (2/3, 2/3), which "separated" them on five units.
    a, _ = _vigilance(3, limit=5, id="a")
    b, _ = _vigilance(3, limit=5, id="b", script=_failing({2, 5, 8, 11, 14}))
    suites = pool([a, b])
    assert [s.units for s in suites] == [[1.0] * 5, pytest.approx([2 / 3] * 5)]
    assert not headline._verdict("vigilance", suites).separates


def test_at_k1_units_are_the_verdicts_and_the_interval_wilsons() -> None:
    result, _ = _vigilance(script=_failing({1}))
    [suite] = pool([result])
    assert suite.samples == 1 and suite.sampling_share is None
    assert suite.units == [1.0, 0.0, 1.0]
    assert (suite.strict_low, suite.strict_high) == wilson_interval(2, 3)


def test_the_pooled_sampling_share_is_the_random_effects_split() -> None:
    # One unit always passing, one passing 1 of 2: no instance variance beyond the sampling's.
    result, _ = _vigilance(2, limit=2, script=_failing({3}))
    [suite] = pool([result])
    assert suite.units == [1.0, 0.5]
    assert suite.sampling_share == 1.0


T_, F_ = True, False


@pytest.mark.parametrize(
    ("verdicts", "share"),
    [
        # The brief's set: σw² = (0 + 0.5) / 2 = 0.25; var(1, 0.5) = 0.125 - 0.25 / 2 = 0.
        ([[T_, T_], [T_, F_]], 1.0),
        # Every unit 1 of 2 (the old formula gave 1.67): σb² = max(0, 0 - 0.25) = 0.
        ([[T_, F_]] * 3, 1.0),
        # σw² = 0.5 / 4 = 0.125; unit means 1, 1, 0, 0.5: var = 0.6875 / 3, less 0.125 / 2,
        # σb² = 1 / 6; share = 0.125 / (0.125 + 1 / 6) = 3 / 7.
        ([[T_, T_], [T_, T_], [F_, F_], [T_, F_]], 3 / 7),
        # No sampling variance at all: σw² = 0, σb² = 0.5.
        ([[T_, T_], [F_, F_]], 0.0),
    ],
)
def test_the_sampling_share_splits_within_from_between(
    verdicts: list[list[bool]], share: float
) -> None:
    found = sampling_share(verdicts)
    assert found is not None and 0 <= found <= 1
    assert found == pytest.approx(share)


def test_the_sampling_share_is_none_at_k1_and_with_no_variance() -> None:
    assert sampling_share([[T_], [F_]]) is None
    assert sampling_share([[T_, T_], [T_, T_]]) is None
    assert sampling_share([[F_, F_, F_]]) is None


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


# --- fix round 1: per-run intervals, McNemar, letter clusters, sample sequences --------------


def _cells(result: RunResult) -> list[Any]:
    """Every per-run cell with a Wilson interval on its pass@1."""
    agg = result.aggregates
    cells: list[Any] = [agg] if agg.pass_at_1_low is not None else []
    cells += list((agg.by_words or {}).values())
    if agg.chronogram is not None:
        cells += list(agg.chronogram.by_words.values())
    if agg.vigilance is not None:
        cells += list(agg.vigilance.by_row.values())
    if agg.turns is not None:
        cells += [*agg.turns.by_turn.values(), agg.turns.conversations]
        cells += [agg.turns.control] if agg.turns.control is not None else []
    if (positions := agg.positions) is not None:
        for group in (
            positions.by_kind,
            positions.by_target_length,
            positions.by_kind_and_length,
        ):
            cells += list(group.values())
    return cells


@pytest.mark.parametrize(
    "args",
    [
        ["--suite", "vigilance"],
        ["--suite", "lipograms"],
        ["--suite", "lipograms", "--ladder", "length"],
        ["--suite", "chronogram"],
        ["--suite", "turns"],
        ["--suite", "positions"],
    ],
)
def test_per_run_intervals_at_k_count_instances_not_samples(
    tmp_path: Path, args: list[str]
) -> None:
    # Ruling I1: Wilson over the instances with a scored sample, successes p̂ · n.
    result = RunResult.load(_fake_run(tmp_path, *args, "--samples", "2"))
    cells = _cells(result)
    assert cells
    for cell in cells:
        assert cell.scored % 2 == 0 and cell.pass_at_1 is not None
        n = cell.scored // 2
        expected = wilson_interval(cell.pass_at_1 * n, n)
        assert expected is not None
        assert (cell.pass_at_1_low, cell.pass_at_1_high) == pytest.approx(expected)


def test_wilson_takes_fractional_successes_and_whole_ones_as_before() -> None:
    assert wilson_interval(3.0, 7) == wilson_interval(3, 7)
    half = wilson_interval(2.5, 4)
    assert half is not None and half[0] < 2.5 / 4 < half[1]
    assert wilson_interval(0.0, 2) == (0.0, wilson_interval(0, 2)[1])  # type: ignore[index]


def test_the_paired_gap_has_no_mcnemar_at_k(tmp_path: Path) -> None:
    sampled = RunResult.load(_fake_run(tmp_path, "--suite", "positions", "--samples", "2"))
    positions = sampled.aggregates.positions
    assert positions is not None
    gaps = [positions.paired_gap, *positions.paired_gap_by_length.values()]
    assert all(g.mcnemar_p is None and g.pairs > 0 for g in gaps)
    data = json.loads(sampled.model_dump_json())["aggregates"]["positions"]
    assert "mcnemar_p" not in data["paired_gap"]
    assert all("mcnemar_p" not in g for g in data["paired_gap_by_length"].values())
    single = RunResult.load(_fake_run(tmp_path, "--suite", "positions"))
    assert single.aggregates.positions is not None
    assert single.aggregates.positions.paired_gap.mcnemar_p is not None


def test_letter_metrics_at_k_cluster_an_instances_samples() -> None:
    # Ruling I1: each instance's samples summed before the cluster-robust interval; Garwood's
    # bound over every hit as before.
    rows = lipogram_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="lipograms")
    asked = [task for task in plan for _ in range(2)]

    def hits(index: int, history: Sequence[Turn], prompt: str) -> str | None:
        extra = {0: 12, 2: 3, 5: 6}.get(index)
        if extra is None:
            return None
        instance = asked[index]
        assert isinstance(instance, Instance)
        letter = str(instance.params["forbidden"])[0]
        return f"```\n{lipogram_witness(instance)} {' '.join([letter * 3] * extra)}\n```"

    result = run(
        rows, Recorder(witness_fake(asked), script=hits), PARAMS, lang="en", seed=1, n=1,
        origin="minted", limit=None, excluded=[], clock=lambda: CLOCK, suite="lipograms",
        samples=2,
    )  # fmt: skip
    letters = result.aggregates.letter_avoidance
    assert letters is not None and letters.hits > 0
    per: dict[str, list[float]] = {}
    flat: list[list[float]] = []
    for record in result.records:
        assert record.report is not None and record.length is not None
        assert isinstance(record.instance, Instance)
        forbidden = str(record.instance.params["forbidden"])
        values = [
            float(forbidden_hits(record.report)),
            float(record.length.words),
            expected_hits(letters_read(record.report), forbidden),
        ]
        flat.append(values)
        total = per.setdefault(record.instance.model_dump_json(), [0.0, 0.0, 0.0])
        for i, v in enumerate(values):
            total[i] += v
    poisson = poisson_interval(letters.hits)

    def rate(units: list[list[float]]) -> tuple[float, float] | None:
        hits_, words = [u[0] for u in units], [u[1] for u in units]
        return _wider(ratio_interval(hits_, words), _scaled(poisson, letters.words))

    clustered, independent = rate(list(per.values())), rate(flat)
    assert clustered is not None and clustered != independent  # the test can tell them apart
    assert letters.hits_per_100_words_high == pytest.approx(100 * clustered[1])
    assert letters.hits_per_100_words_low == pytest.approx(max(0.0, 100 * clustered[0]))
    share = _wider(
        ratio_interval([u[0] for u in per.values()], [u[2] for u in per.values()]),
        _scaled(poisson, letters.expected_hits),
    )
    assert share is not None
    assert letters.avoidance_ratio_low == pytest.approx(1 - share[1])


def test_mcnemar_is_gated_on_one_sample_not_on_the_data() -> None:
    # Every unit happens to be 0 or 1, but they are sample means: no McNemar.
    a, _ = _vigilance(2, limit=3, script=_failing({0, 1}), id="a")
    b, _ = _vigilance(2, limit=3, id="b")
    pooled = pool([a, b])
    [c] = compare("a", "b", pooled)
    assert [s.units for s in pooled] == [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    assert c.mcnemar_p is None and c.discordant is None


def test_every_sample_lists_the_same_instances() -> None:
    result, _ = _vigilance(2, limit=2)
    r = result.records
    data = result.model_dump()
    for records in ([r[0], r[3], r[2], r[1]], [r[0], r[1], r[2]]):
        with pytest.raises(ValueError, match="sample 1 lists other instances than sample 0"):
            RunResult.model_validate({**data, "records": [x.model_dump() for x in records]})


def test_per_run_intervals_count_a_repeated_instance_twice() -> None:
    # Fix round 2: instances are counted by position (records per sample index), so a plan
    # that repeats an instance has two of it.
    result, _ = _vigilance(2, limit=1, script=_failing({1}))
    first, second = result.records
    records = [first, first, second, second]
    data = {**result.model_dump(), "records": [r.model_dump() for r in records]}
    data["aggregates"] = Aggregates.from_records(records).model_dump()
    repeated = RunResult.model_validate(data)
    agg = repeated.aggregates
    assert agg.scored == 4 and agg.pass_at_1 == 0.5
    expected = wilson_interval(0.5 * 2, 2)
    assert (agg.pass_at_1_low, agg.pass_at_1_high) == expected
    assert agg.vigilance is not None
    [row] = agg.vigilance.by_row.values()
    assert (row.pass_at_1_low, row.pass_at_1_high) == expected


def test_an_instance_missing_from_one_sample_keeps_the_others_aligned() -> None:
    # Fix round 3: a subset (a turn of conversations that ended early in one sample) lacks
    # instance 0's second sample; instance 1's two samples are still one instance.
    result, _ = _vigilance(2, limit=2)
    first, _, second, again = result.records
    clusters = _clusters([first, second, again])
    assert clusters is not None
    assert clusters[1] == clusters[2] != clusters[0]
