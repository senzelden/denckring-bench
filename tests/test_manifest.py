"""Run manifest, aggregates and the JSON result (spec D5, D7; rulings R21, R22)."""

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from denckring import Report, Violation

from denckring_bench import __version__
from denckring_bench import run as run_module
from denckring_bench.extract import Extraction, ExtractionStatus
from denckring_bench.manifest import (
    PER_CHECK_PROVENANCE,
    Aggregates,
    InstanceRecord,
    RunResult,
    run_provenance,
)
from denckring_bench.mint import Instance, from_fixture, mintable_pool, word_source
from denckring_bench.models import Completion, FakeModel, SamplingParams
from denckring_bench.prompts import PROMPT_TEMPLATE_VERSION
from denckring_bench.run import run
from denckring_bench.taxonomy import UNCLASSIFIED, UNMAPPED, failure_class, taxonomy_version
from denckring_bench.tiers import Row
from denckring_bench.upstream import BenchSource, UpstreamSource

FIXED = datetime(2026, 9, 29, 12, 34, 56, tzinfo=UTC)
TIME_LIKE = ("time", "date", "clock", "started", "_at", "when")


def _fake_run(rows: list[Row] | None = None, **overrides: Any) -> RunResult:
    pool, excluded = mintable_pool("en")
    kwargs: dict[str, Any] = {
        "lang": "en",
        "seed": 4,
        "n": 1,
        "origin": "minted",
        "limit": 6,
        "excluded": excluded,
        "clock": lambda: FIXED,
    }
    kwargs.update(overrides)
    model = FakeModel(lambda p: "```\nA plain little text.\n```", id="fake-model")
    return run(
        pool if rows is None else rows, model, SamplingParams(max_tokens=99, effort="low"), **kwargs
    )


# --- manifest -------------------------------------------------------------------------------


def test_manifest_records_what_reproduces_the_run() -> None:
    m = _fake_run().manifest
    assert m.bench_version == __version__
    assert (m.model_id, m.seed, m.n, m.lang, m.origin, m.limit) == (
        "fake-model",
        4,
        1,
        "en",
        "minted",
        6,
    )
    assert m.sampling == SamplingParams(max_tokens=99, effort="low")
    assert m.prompt_template_version == PROMPT_TEMPLATE_VERSION
    assert m.word_source == word_source("en")
    assert m.python_version.count(".") == 2


def test_fixture_runs_draw_no_words() -> None:
    rows, _ = mintable_pool("en")
    with_fixture = [r for r in rows if from_fixture(r.procedure_id, "en")]
    assert _fake_run(with_fixture[:2], origin="fixture").manifest.word_source is None


def test_fixture_runs_record_no_n() -> None:
    # A fixture plan is every fixture instance; `n` did not shape it, so it is not stated.
    rows, _ = mintable_pool("en")
    with_fixture = [r for r in rows if from_fixture(r.procedure_id, "en")]
    assert _fake_run(with_fixture[:2], origin="fixture").manifest.n is None
    assert _fake_run().manifest.n == 1


def test_manifest_records_the_upstream_source(monkeypatch: pytest.MonkeyPatch) -> None:
    source = UpstreamSource(
        direct_url={"url": "file:///x", "dir_info": {"editable": True}}, git_head="abc", dirty=True
    )
    monkeypatch.setattr(run_module, "upstream_source", lambda: source)
    assert _fake_run().manifest.upstream_source == source
    monkeypatch.setattr(run_module, "upstream_source", lambda: None)
    assert _fake_run().manifest.upstream_source is None


def test_manifest_records_the_bench_source(monkeypatch: pytest.MonkeyPatch) -> None:
    source = BenchSource(git_head="abc", dirty=True)
    monkeypatch.setattr(run_module, "bench_source", lambda: source)
    assert _fake_run().manifest.bench_source == source
    monkeypatch.setattr(run_module, "bench_source", lambda: None)
    assert _fake_run().manifest.bench_source is None


def test_fixed_clock_gives_the_fixed_utc_timestamp() -> None:
    assert _fake_run().manifest.started_at == "2026-09-29T12:34:56+00:00"
    east = datetime(2026, 9, 29, 14, 34, 56, tzinfo=timezone(timedelta(hours=2)))
    assert _fake_run(clock=lambda: east).manifest.started_at == "2026-09-29T12:34:56+00:00"


def test_naive_clock_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone"):
        _fake_run(clock=lambda: datetime(2026, 9, 29, 12, 0))


def _keys(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [k for k, v in value.items() for k in (k, *_keys(v))]
    if isinstance(value, list):
        return [k for v in value for k in _keys(v)]
    return []


def test_the_timestamp_lives_on_the_manifest_only() -> None:
    result = _fake_run()
    assert not [f for f in Report.model_fields if any(t in f for t in TIME_LIKE)]
    reports = [r.report for r in result.records if r.report is not None]
    assert reports, "the fake run must check something"
    for report in reports:
        assert report.provenance is not None
        keys = _keys(report.provenance.model_dump())
        assert not [k for k in keys if any(t in k.lower() for t in TIME_LIKE)]
    provenance = reports[0].provenance
    assert provenance is not None
    assert result.manifest.denckring_provenance == provenance.model_dump(
        exclude=set(PER_CHECK_PROVENANCE)
    )
    # The fixed clock makes `finished_at` equal `started_at`: both on the manifest, nowhere else.
    assert result.model_dump_json().count(result.manifest.started_at) == 2


def test_mixed_provenance_raises() -> None:
    records = _fake_run().records
    scored = [r for r in records if r.report is not None]
    report = scored[0].report
    assert report is not None and report.provenance is not None
    other = report.model_copy(
        update={"provenance": report.provenance.model_copy(update={"denckring": "9.9.9"})}
    )
    mixed = [*records, scored[0].model_copy(update={"report": other})]
    with pytest.raises(ValueError, match="provenance"):
        run_provenance(mixed)


def test_per_check_policy_may_differ_within_a_run() -> None:
    records = _fake_run().records
    scored = [r for r in records if r.report is not None]
    report = scored[0].report
    assert report is not None and report.provenance is not None
    flipped = report.model_copy(
        update={
            "provenance": report.provenance.model_copy(
                update={"fold_diacritics": not report.provenance.fold_diacritics}
            )
        }
    )
    both = [*records, scored[0].model_copy(update={"report": flipped})]
    assert run_provenance(both) == run_provenance(records)
    assert run_provenance(both) is not None


def test_no_scored_record_means_no_provenance() -> None:
    assert run_provenance([]) is None


def test_json_round_trip(tmp_path: Path) -> None:
    result = _fake_run()
    path = tmp_path / "run.json"
    result.write(path)
    assert RunResult.load(path) == result
    assert path.read_text(encoding="utf-8").startswith("{\n  ")
    started = json.loads(path.read_text(encoding="utf-8"))["manifest"]["started_at"]
    assert started == "2026-09-29T12:34:56+00:00"


# --- aggregate arithmetic on hand-built records ---------------------------------------------


def _record(
    pid: str,
    family: str,
    external: bool,
    status: ExtractionStatus | None,
    score: float | None = None,
    rules: tuple[str, ...] = (),
    tokens: tuple[int, int] = (0, 0),
    latency: float = 0.0,
    stop_reason: str = "end_turn",
) -> InstanceRecord:
    instance = Instance(procedure_id=pid, lang="en", params={}, seed=1, origin="minted")
    completion = None
    if status is not None:
        completion = Completion(
            text="",
            stop_reason=stop_reason,
            refusal_category=None,
            input_tokens=tokens[0],
            output_tokens=tokens[1],
            latency_s=latency,
            model="m",
        )
    report = None
    if score is not None:
        report = Report(
            procedure=pid,
            satisfied=score == 1.0,
            score=score,
            violations=[Violation(rule=r, found="f", expected="e") for r in rules],
        )
    return InstanceRecord(
        instance=instance,
        row_external_proof=external,
        family=family,
        prompt="p",
        completion=completion,
        error=None if status is not None else "OSError: x",
        extraction=None if status is None else Extraction(status=status, text=None),
        report=report,
    )


def test_aggregate_arithmetic() -> None:
    records = [
        # A satisfied report's violations (none upstream today) are not failures to count.
        _record("a", "lipogram", True, "fenced", 1.0, ("advisory",), (10, 20), 1.0),
        _record("a", "lipogram", True, "bare", 0.5, ("letter", "letter"), (10, 30), 2.0),
        _record("b", "acrostic", False, "fenced", 0.0, ("initial",), (5, 5), 3.0),
        _record("b", "acrostic", False, "ambiguous", tokens=(1, 1), latency=2.0),
        _record("b", "acrostic", False, None),
    ]
    agg = Aggregates.from_records(records)
    assert (agg.instances, agg.scored, agg.error) == (5, 3, 1)
    assert agg.extraction == {"fenced": 2, "bare": 1, "empty": 0, "ambiguous": 1, "refused": 0}
    assert agg.extraction_failure_rate == 2 / 5
    assert agg.pass_at_1 == 1 / 3
    assert agg.pass_at_1_strict == 1 / 5
    assert agg.score_at_1 == 0.5
    assert (agg.tokens_in, agg.tokens_out) == (26, 56)
    assert agg.latency_mean_s == 2.0
    assert agg.violation_rules == {"letter": 2, "initial": 1}

    lip, acr = agg.by_family["lipogram"], agg.by_family["acrostic"]
    assert (lip.instances, lip.scored, lip.pass_at_1, lip.score_at_1) == (2, 2, 0.5, 0.75)
    assert lip.pass_at_1_strict == 0.5
    assert (acr.instances, acr.scored, acr.pass_at_1, acr.score_at_1) == (3, 1, 0.0, 0.0)
    assert acr.pass_at_1_strict == 0.0
    assert agg.by_proof["external"] == lip
    assert agg.by_proof["constructed"] == acr


def test_failure_classes_count_each_failed_scored_report_once_per_class() -> None:
    records = [
        # Two classes in one report: counted once in each, however many violations.
        _record("a", "x", True, "fenced", 0.5, ("forbidden_letter",) * 3 + ("missing_letter",)),
        _record("a", "x", True, "fenced", 0.0, ("wrong_initial",)),
        _record("a", "x", True, "fenced", 0.0, ("not_a_rule_upstream",)),
        # Neither a satisfied report nor an unscored instance is a classified failure.
        _record("a", "x", True, "fenced", 1.0, ("forbidden_letter",)),
        _record("a", "x", True, "ambiguous"),
        _record("a", "x", True, None),
    ]
    three = ("forbidden_letter", "missing_letter", "wrong_initial")
    assert len({failure_class(r) for r in three}) == 3, "precondition: three distinct classes"
    agg = Aggregates.from_records(records)
    assert agg.failure_classes == {
        failure_class("forbidden_letter"): 1,
        failure_class("missing_letter"): 1,
        failure_class("wrong_initial"): 1,
        UNMAPPED: 1,
    }
    assert agg.violation_rules["forbidden_letter"] == 3  # the raw counts stay per violation
    assert Aggregates.from_records([]).failure_classes == {}


def test_a_failed_report_without_violations_is_unclassified() -> None:
    records = [_record("a", "x", True, "fenced", 0.5), _record("a", "x", True, "fenced", 1.0)]
    assert Aggregates.from_records(records).failure_classes == {UNCLASSIFIED: 1}


def test_manifest_records_the_taxonomy_version() -> None:
    assert _fake_run().manifest.taxonomy_version == taxonomy_version()


def test_truncated_counts_completions_stopped_by_max_tokens() -> None:
    records = [
        _record("a", "x", True, "fenced", 0.0, stop_reason="max_tokens"),
        _record("a", "x", True, "empty", stop_reason="max_tokens"),
        _record("a", "x", True, "fenced", 1.0),
        _record("a", "x", True, "refused", stop_reason="refusal"),
        _record("a", "x", True, None),
    ]
    assert Aggregates.from_records(records).truncated == 2
    assert Aggregates.from_records([]).truncated == 0


def test_nothing_scored_leaves_headline_rates_undefined() -> None:
    agg = Aggregates.from_records([_record("a", "x", True, None)])
    assert (agg.pass_at_1, agg.score_at_1, agg.latency_mean_s) == (None, None, None)
    assert agg.pass_at_1_strict == 0.0
    assert agg.extraction_failure_rate == 1.0


def test_empty_run_has_no_rates() -> None:
    agg = Aggregates.from_records([])
    assert (agg.instances, agg.pass_at_1, agg.pass_at_1_strict) == (0, None, None)
    assert agg.extraction_failure_rate is None


# --- results written before repair@k still load (they were K = 0 runs) ---------------------

PRE_REPAIR = Path(__file__).parent / "data" / "pre-repair-result.json"


def test_a_result_written_before_repair_at_k_loads_as_a_single_turn_run() -> None:
    raw = json.loads(PRE_REPAIR.read_text(encoding="utf-8"))
    assert "repair_rounds" not in raw["manifest"], "the fixture must predate repair@k"
    assert "repairs" not in raw["records"][0]
    result = RunResult.load(PRE_REPAIR)
    assert (result.manifest.repair_rounds, result.manifest.feedback_template_version) == (0, None)
    assert all(r.repairs == [] for r in result.records)
    agg = result.aggregates
    assert agg.repair_at_k == ([] if agg.pass_at_1 is None else [agg.pass_at_1])
    assert (agg.repairs, agg.repair_unscored, agg.repair_tokens_in, agg.repair_tokens_out) == (
        0,
        0,
        0,
        0,
    )


def test_a_result_written_before_the_strict_list_and_bench_source_still_loads() -> None:
    raw = json.loads(PRE_REPAIR.read_text(encoding="utf-8"))
    assert "repair_at_k_strict" not in raw["aggregates"]
    assert "bench_source" not in raw["manifest"]
    result = RunResult.load(PRE_REPAIR)
    agg = result.aggregates
    assert agg.repair_at_k_strict == [agg.pass_at_1_strict]
    assert agg.repair_at_k_strict[0] == agg.pass_at_1_strict  # the K = 0 invariant
    assert (agg.repair_truncated, result.manifest.bench_source) == (0, None)
    raw["aggregates"]["pass_at_1_strict"] = None
    assert Aggregates.model_validate(raw["aggregates"]).repair_at_k_strict == []


def test_a_result_written_before_the_taxonomy_gets_its_classes_from_its_records() -> None:
    raw = json.loads(PRE_REPAIR.read_text(encoding="utf-8"))
    assert "failure_classes" not in raw["aggregates"]
    assert raw["aggregates"]["violation_rules"], "the fixture must have failures to classify"
    result = RunResult.load(PRE_REPAIR)
    assert result.manifest.taxonomy_version is None
    assert result.aggregates.failure_classes
    assert result.aggregates.failure_classes == (
        Aggregates.from_records(result.records).failure_classes
    )
    assert Aggregates.model_validate(raw["aggregates"]).failure_classes == {}


def test_an_old_result_with_nothing_scored_has_an_empty_repair_at_k() -> None:
    raw = json.loads(PRE_REPAIR.read_text(encoding="utf-8"))
    raw["aggregates"]["pass_at_1"] = None
    assert Aggregates.model_validate(raw["aggregates"]).repair_at_k == []
