"""The headline and the selection criterion (spec D13, rulings R156-R158): the seeded bootstrap,
`headline`, `criterion` and what `report` prints of them. No network."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from denckring_bench.cli import app
from denckring_bench.headline import (
    HEADLINE_VERSION,
    HeadlineSet,
    criterion,
    headline,
    load_set,
    not_at_criterion_level,
    unjudged,
    without_criterion_level,
)
from denckring_bench.manifest import Aggregates, RunResult
from denckring_bench.models import Backend, OllamaInfo
from denckring_bench.pooling import PooledSuite, pool
from denckring_bench.protocol import versions
from denckring_bench.reasoning import Level
from denckring_bench.stats import bootstrap_mean_interval, wilson_interval
from denckring_bench.upstream import BenchSource

#: Every headline version's set as it was chosen: a new set is a new version, and a version's
#: suites never change (spec D13, R158). Append; never rewrite.
HISTORY: dict[str, dict[str, Any]] = {
    "0": {"version": "0", "provisional": True, "suites": {}, "reference_models": []},
    "1": {
        "version": "1",
        "provisional": True,
        "suites": {
            "chronogram": "f90e96f0688f4981",
            "constraints-hard": "5054e8d01e4b4648",
            "lipograms": "5a2d59a274708ab9",
            "lipograms-length": "9418791c6f7b31dc",
            "vigilance": "cf3a5670e0900f66",
        },
        "reference_models": ["gemma4:e4b-it-q4_K_M", "gpt-oss:20b"],
    },
    "2": {
        "version": "2",
        "provisional": False,
        "suites": {
            "chronogram": "f90e96f0688f4981",
            "constraints-hard": "5054e8d01e4b4648",
            "lipograms": "5a2d59a274708ab9",
            "lipograms-length": "9418791c6f7b31dc",
            "vigilance": "cf3a5670e0900f66",
        },
        "reference_models": ["claude-sonnet-5-5", "gemma4:e4b-it-q4_K_M", "gpt-oss:20b"],
    },
    "3": {
        "version": "3",
        "provisional": False,
        "protocol": "1",
        "suites": {
            "chronogram": "f90e96f0688f4981",
            "constraints-hard": "5054e8d01e4b4648",
            "lipograms": "5a2d59a274708ab9",
            "lipograms-length": "9418791c6f7b31dc",
            "vigilance": "cf3a5670e0900f66",
        },
        "reference_models": ["claude-sonnet-5-5", "gemma4:e4b-it-q4_K_M", "gpt-oss:20b"],
    },
    "4": {
        "version": "4",
        "provisional": False,
        "protocol": "1",
        "suites": {
            "chronogram": "36325c74d124effc",
            "constraints-hard": "81c6e8250ae19e32",
            "lipograms": "7cb42bbb37435cf2",
            "lipograms-length": "2467e27e32028998",
            "vigilance": "ef997dda2c8b68cd",
        },
        "reference_models": ["claude-sonnet-5-5", "gemma4:e4b-it-q4_K_M", "gpt-oss:20b"],
    },
    "5": {
        "version": "5",
        "provisional": False,
        "protocol": "2",
        "suites": {
            "chronogram": "c6a261ccdcc35e36",
            "constraints-hard": "afd1db04c853f953",
            "lipograms": "0bab44cd33719d35",
            "lipograms-length": "d259c6bff6be264e",
            "vigilance": "0f0163862b5189c1",
        },
        "reference_models": [
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
            "gemma4:e4b-it-q4_K_M",
            "gpt-6-luna",
            "gpt-oss:20b",
            "mistral-small-2603",
        ],
    },
}

#: Version "0": chosen nothing, so `report` scores nobody.
UNCHOSEN_SET = HeadlineSet.model_validate(HISTORY["0"])

#: A suite definition's fingerprint, for pooled suites built by hand.
FP = "0123456789abcdef"


def _set(*labels: str, fp: str = FP, provisional: bool = True) -> HeadlineSet:
    return HeadlineSet(
        version="1",
        provisional=provisional,
        suites=dict.fromkeys(labels, fp),
        reference_models=("a", "b"),
    )


def _pooled(
    model: str,
    label: str,
    rate: float,
    n: int = 100,
    refusal: float | None = 0.0,
    fp: str = FP,
    level: Level | None = "high",
) -> PooledSuite:
    hits = round(rate * n)
    units = [1.0] * hits + [0.0] * (n - hits)
    wilson = wilson_interval(hits, n)
    return PooledSuite(
        model_id=model,
        level=level,
        label=label,
        seeds=(1,),
        aggregates=Aggregates.from_records([]).model_copy(update={"refusal_rate": refusal}),
        units=units,
        unit_keys=[f"k{i}" for i in range(n)],
        unit_rows=["row"] * n,
        strict=hits / n if n else None,
        strict_low=None if wilson is None else wilson[0],
        strict_high=None if wilson is None else wilson[1],
        per_seed_strict={1: hits / n if n else None},
        fingerprint=fp,
        backend="fake",
        departures=(),
        departures_by_protocol=dict.fromkeys(versions(), ()),
    )


def _departing(suite: PooledSuite, *found: str) -> PooledSuite:
    """`suite` departing from every protocol version by `found`."""
    return suite.model_copy(
        update={"departures": found, "departures_by_protocol": dict.fromkeys(versions(), found)}
    )


# --- the bootstrap --------------------------------------------------------------------------


def test_bootstrap_is_reproducible_and_brackets_the_mean() -> None:
    units = {"a": [True] * 30 + [False] * 70, "b": [True] * 60 + [False] * 40}
    first = bootstrap_mean_interval(units)
    assert first == bootstrap_mean_interval(units)
    assert first is not None and first[0] < 0.45 < first[1]


def test_bootstrap_narrows_with_more_units() -> None:
    small = bootstrap_mean_interval({"a": [True, False] * 10})
    large = bootstrap_mean_interval({"a": [True, False] * 500})
    assert small and large and (large[1] - large[0]) < (small[1] - small[0])


def test_an_empty_group_has_no_interval() -> None:
    assert bootstrap_mean_interval({"a": [True], "b": []}) is None
    assert bootstrap_mean_interval({}) is None


def test_bootstrap_weighs_groups_equally_not_units() -> None:
    # 10 units all passing and 1000 all failing: the equal-weight mean is 0.5, the unit mean 0.01.
    interval = bootstrap_mean_interval({"a": [True] * 10, "b": [False] * 1000}, resamples=200)
    assert interval == (0.5, 0.5)


def test_bootstrap_depends_on_its_seed_and_refuses_no_resamples() -> None:
    units = {"a": [True] * 7 + [False] * 13, "b": [True] * 3 + [False] * 14}
    assert bootstrap_mean_interval(units, 5, seed=1) != bootstrap_mean_interval(units, 5, seed=2)
    with pytest.raises(ValueError):
        bootstrap_mean_interval(units, resamples=0)


# --- the set --------------------------------------------------------------------------------


def test_version_0_has_no_headline() -> None:
    assert UNCHOSEN_SET.suites == {} and UNCHOSEN_SET.reference_models == ()


def test_the_shipped_set_is_its_versions_recorded_set() -> None:
    chosen = load_set()
    assert chosen.version == HEADLINE_VERSION
    assert HeadlineSet.model_validate(HISTORY[chosen.version]) == chosen


def test_the_shipped_set_is_the_newest_recorded_version() -> None:
    # A chosen set is shipped: appending a version to the history without shipping it fails.
    assert max(HISTORY, key=int) == HEADLINE_VERSION


def test_only_version_0_has_no_suites() -> None:
    with pytest.raises(ValueError):
        HeadlineSet(version="1", provisional=True, suites={}, reference_models=("a", "b"))
    with pytest.raises(ValueError):
        HeadlineSet(version="0", provisional=True, suites={"vigilance": FP}, reference_models=())


def test_a_chosen_set_has_two_reference_models() -> None:
    assert _set("vigilance").reference_models == ("a", "b")
    for models in [(), ("a",), ("a", "a")]:
        with pytest.raises(ValueError, match="two reference models"):
            HeadlineSet(
                version="1", provisional=True, suites={"vigilance": FP}, reference_models=models
            )


@pytest.mark.parametrize("label", ["vigilanse", "constraints", "compose4-easy", "s"])
def test_a_chosen_set_names_only_suite_labels(label: str) -> None:
    with pytest.raises(ValueError, match="not a suite label"):
        _set("vigilance", label)


@pytest.mark.parametrize("fp", ["", "0123", FP.upper(), FP + "0"])
def test_a_chosen_suite_records_a_fingerprint(fp: str) -> None:
    with pytest.raises(ValueError, match="fingerprint"):
        _set("vigilance", fp=fp)


# --- the headline ---------------------------------------------------------------------------


def test_the_headline_is_the_mean_of_the_sets_suites_only() -> None:
    chosen = _set("vigilance", "turns")
    pooled = [_pooled("m", "vigilance", 0.2), _pooled("m", "turns", 0.6), _pooled("m", "z", 1.0)]
    h = headline("m@high", pooled, chosen)
    assert h.mean == pytest.approx(0.4) and h.missing == ()
    assert h.low is not None and h.high is not None and h.low < 0.4 < h.high
    assert (h.version, h.provisional) == ("1", True)


def test_the_headline_reads_only_its_models_suites() -> None:
    chosen = _set("vigilance", provisional=False)
    pooled = [_pooled("other", "vigilance", 1.0), _pooled("m", "vigilance", 0.2)]
    assert headline("m@high", pooled, chosen).mean == pytest.approx(0.2)


def test_a_model_missing_a_headline_suite_gets_no_number() -> None:  # Review Focus 3
    chosen = _set("vigilance", "turns")
    h = headline("m@high", [_pooled("m", "vigilance", 0.2)], chosen)
    assert h.mean is None and h.missing == ("turns",) and h.mismatched == ()
    assert h.low is None and h.high is None


def test_a_headline_suite_with_no_units_counts_as_missing() -> None:
    chosen = _set("vigilance", "turns")
    h = headline(
        "m@high", [_pooled("m", "vigilance", 0.2), _pooled("m", "turns", 0.0, n=0)], chosen
    )
    assert h.mean is None and h.missing == ("turns",)


def test_a_suite_run_under_another_definition_is_mismatched() -> None:
    chosen = _set("vigilance", "turns", "chronogram")
    other = "fedcba9876543210"
    pooled = [_pooled("m", "vigilance", 0.2), _pooled("m", "turns", 0.6, fp=other)]
    h = headline("m@high", pooled, chosen)
    assert h.mean is None and h.low is None and h.high is None
    assert h.missing == ("chronogram",) and h.mismatched == ("turns",)


# --- the criterion --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rates", "refusal", "clause"),
    [
        ({"a": 0.5, "b": 0.1}, 0.2, "refusal_ok"),  # a provider refuses > 10%
        ({"a": 0.95, "b": 0.6}, 0.0, "headroom_ok"),  # best > 0.85
        ({"a": 0.05, "b": 0.0}, 0.0, "floor_ok"),  # nobody reaches 0.15
        ({"a": 0.50, "b": 0.48}, 0.0, "separates"),  # intervals overlap
    ],
)
def test_each_clause_can_keep_a_suite_out(
    rates: dict[str, float], refusal: float, clause: str
) -> None:
    pooled = [
        _pooled(m, "s", r, n=100, refusal=refusal if m == "a" else 0.0) for m, r in rates.items()
    ]
    [verdict] = criterion(pooled)
    assert getattr(verdict, clause) is False and not verdict.enters


def test_a_separating_suite_with_headroom_enters() -> None:
    pooled = [_pooled("a", "s", 0.6, n=100), _pooled("b", "s", 0.1, n=100)]
    assert criterion(pooled)[0].enters


def test_the_clauses_bounds_are_inclusive() -> None:
    # Refusing exactly 10%, a best of exactly 0.85 and a best of exactly 0.15 all pass.
    at_bounds = [_pooled("a", "s", 0.85, refusal=0.1), _pooled("b", "s", 0.15)]
    [verdict] = criterion(at_bounds)
    assert verdict.refusal_ok and verdict.headroom_ok and verdict.floor_ok


def test_an_unknown_refusal_rate_counts_as_none() -> None:
    pooled = [_pooled("a", "s", 0.6, refusal=None), _pooled("b", "s", 0.1)]
    assert criterion(pooled)[0].refusal_ok


def test_a_label_pooled_for_one_model_gets_no_verdict() -> None:
    pooled = [_pooled("a", "s", 0.6), _pooled("b", "s", 0.1), _pooled("a", "t", 0.5)]
    assert [v.label for v in criterion(pooled)] == ["s"]
    assert unjudged(pooled) == {"t": "pooled for 1 model (a); the criterion needs at least 2"}


def test_a_label_with_a_run_off_the_protocol_gets_no_verdict() -> None:  # R165
    off = _departing(_pooled("b", "s", 0.1), "max_tokens 16000, not 32000")
    pooled = [_pooled("a", "s", 0.6), off]
    assert criterion(pooled) == []
    assert unjudged(pooled) == {"s": "run off protocol 2 by b"}


def test_the_off_protocol_reason_names_every_such_model() -> None:
    pooled = [_departing(_pooled(m, "s", 0.5), "think off, not on") for m in ("b", "a", "b")]
    assert unjudged(pooled) == {"s": "run off protocol 2 by a, b"}


def test_a_label_excluded_on_a_backend_gets_no_verdict() -> None:  # R164
    pooled = [_pooled("a", "positions", 0.6), _pooled("b", "positions", 0.1)]
    assert criterion(pooled) == []
    assert unjudged(pooled) == {"positions": "excluded on anthropic (R164)"}


def test_a_label_run_under_different_definitions_gets_no_verdict() -> None:
    other = "fedcba9876543210"
    pooled = [_pooled("a", "s", 0.6), _pooled("b", "s", 0.1, fp=other)]
    assert criterion(pooled) == []
    assert unjudged(pooled) == {
        "s": f"suite differs across models (fingerprints a={FP}, b={other})"
    }


def test_a_verdict_carries_the_suites_fingerprint() -> None:
    assert criterion([_pooled("a", "s", 0.6), _pooled("b", "s", 0.1)])[0].fingerprint == FP


def test_touching_intervals_do_not_separate() -> None:
    low = _pooled("a", "s", 0.3).model_copy(update={"strict_low": 0.2, "strict_high": 0.4})
    high = _pooled("b", "s", 0.6).model_copy(update={"strict_low": 0.4, "strict_high": 0.7})
    assert not criterion([low, high])[0].separates
    apart = high.model_copy(update={"strict_low": 0.41})
    assert criterion([low, apart])[0].separates


@pytest.mark.parametrize("label", ["transforms-easy", "transforms-hard"])
def test_transforms_never_get_a_verdict(label: str) -> None:  # R155
    pooled = [_pooled("a", label, 0.6), _pooled("b", label, 0.1)]
    assert criterion(pooled) == []
    assert unjudged(pooled) == {label: "never a headline suite (R155)"}


def test_a_set_naming_a_transforms_suite_is_refused() -> None:  # R155
    with pytest.raises(ValueError, match="R155"):
        _set("vigilance", "transforms-easy")


# --- the report command ---------------------------------------------------------------------


def _fake_path(
    tmp_path: Path,
    seed: int,
    model: str,
    *args: str,
    source: BenchSource | None = None,
    level: Level = "high",
) -> Path:
    """A real result file, written by `run --fake` with `args`, under the model id `model`,
    from a clean bench checkout unless `source` says otherwise, and recorded at `level` (a fake
    records no level, so the criterion, applied at high, R177, would pass it by)."""
    name = re.sub(r"[^A-Za-z0-9]+", "_", " ".join(args)) or "default"
    out = tmp_path / f"{model}-{level}-{name}-seed{seed}.json"
    raw = tmp_path / f"raw-{name}-seed{seed}.json"
    if not raw.exists():
        argv = ["run", "--fake", "--seed", str(seed), *args, "--out", str(raw)]
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, result.output
    loaded = RunResult.load(raw)
    clean = BenchSource(git_head="0" * 40, dirty=False)
    sampling = loaded.manifest.sampling.model_copy(update={"reasoning": level})
    manifest = loaded.manifest.model_copy(
        update={"model_id": model, "bench_source": source or clean, "sampling": sampling}
    )
    renamed = loaded.model_copy(update={"manifest": manifest})
    out.write_text(renamed.model_dump_json(), encoding="utf-8")
    return out


def test_report_says_the_headline_is_not_yet_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("denckring_bench.cli.headline.load_set", lambda: UNCHOSEN_SET)
    paths = [_fake_path(tmp_path, s, "m", "--suite", "vigilance") for s in (1, 2)]
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    assert out.exit_code == 0, out.output
    assert out.output.splitlines()[-2] == "headline: not yet chosen (spec D13, R158)"
    assert "criterion" not in out.output


def test_report_prints_a_headline_after_each_models_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [_fake_path(tmp_path, 1, m, "--suite", "vigilance") for m in ("a", "b")]
    paths.append(_fake_path(tmp_path, 1, "c", "--suite", "turns"))
    [vigilance] = {s.fingerprint for s in pool([RunResult.load(p) for p in paths[:2]])}
    chosen = _set("vigilance", fp=vigilance)
    monkeypatch.setattr("denckring_bench.cli.headline.load_set", lambda: chosen)
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    assert out.exit_code == 0, out.output
    lines = out.output.splitlines()
    heads = [i for i, line in enumerate(lines) if line.startswith("headline")]
    models = [i for i, line in enumerate(lines) if line.startswith("model=")]
    assert len(heads) == 3 and all(m < h for m, h in zip(models, heads, strict=True))
    assert re.fullmatch(
        r"headline v1 provisional: \d\.\d{3} \(\d\.\d{3}-\d\.\d{3}\)", lines[heads[0]]
    )
    assert lines[heads[2]] == "headline v1: none (missing: vigilance)"


def test_report_names_a_mismatched_headline_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("denckring_bench.cli.headline.load_set", lambda: _set("vigilance"))
    paths = [_fake_path(tmp_path, 1, "a", "--suite", "vigilance")]
    target = tmp_path / "pooled.json"
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--out", str(target)])
    assert out.exit_code == 0, out.output
    assert "headline v1: none (mismatched: vigilance)" in out.output.splitlines()
    [written] = json.loads(target.read_text(encoding="utf-8"))["headlines"]
    assert written["mismatched"] == ["vigilance"] and written["missing"] == []
    assert written["subject"] == "a@high"  # R177


def test_report_criterion_prints_one_line_per_label_and_the_skipped(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, 1, m, "--suite", "vigilance") for m in ("a", "b")]
    paths.append(_fake_path(tmp_path, 1, "a", "--suite", "turns"))
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--criterion"])
    assert out.exit_code == 0, out.output
    assert re.search(
        r"^vigilance fingerprint=[0-9a-f]{16} refusal=(ok|NO) headroom=(ok|NO) floor=(ok|NO) "
        r"separates=(ok|NO) -> (enters|stays out)$",
        out.output,
        re.MULTILINE,
    )
    assert "turns skipped: pooled for 1 model (a); the criterion needs at least 2" in out.output
    assert (
        "criterion (spec D13, R157; at reasoning high, D15 R177; compliance under protocol 2):"
        in out.output.splitlines()
    )


def test_report_criterion_skips_a_suite_run_off_the_protocol(tmp_path: Path) -> None:
    paths = [
        _fake_path(tmp_path, 1, "a", "--suite", "vigilance"),
        _fake_path(tmp_path, 1, "b", "--suite", "vigilance", "--max-tokens", "16000"),
    ]
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--criterion"])
    assert out.exit_code == 0, out.output
    assert "vigilance skipped: run off protocol 2 by b" in out.output
    assert "vigilance fingerprint=" not in out.output


def test_report_writes_the_headline_beside_the_pooled_suites(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, 1, "m", "--suite", "vigilance")]
    target = tmp_path / "pooled.json"
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--out", str(target)])
    assert out.exit_code == 0, out.output
    data = json.loads(target.read_text(encoding="utf-8"))
    assert HeadlineSet.model_validate(data["headline_set"]) == load_set()
    [written] = data["headlines"]
    assert written["version"] == HEADLINE_VERSION and written["mean"] is None


def test_report_writes_no_headline_under_version_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("denckring_bench.cli.headline.load_set", lambda: UNCHOSEN_SET)
    paths = [_fake_path(tmp_path, 1, "m", "--suite", "vigilance")]
    target = tmp_path / "pooled.json"
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--out", str(target)])
    assert out.exit_code == 0, out.output
    assert json.loads(target.read_text(encoding="utf-8"))["headlines"] == []


def test_report_prints_the_truncation_rate(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, 1, "m", "--suite", "vigilance")]
    [pooled] = pool([RunResult.load(p) for p in paths])
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    instances = pooled.aggregates.instances
    assert f"truncated=0/{instances} (0.000)" in out.output


@pytest.mark.parametrize(
    ("source", "warned"),
    [
        (BenchSource(git_head="0" * 40, dirty=False), None),
        (BenchSource(git_head="0" * 40, dirty=True), "ran on a dirty checkout"),
    ],
)
def test_report_warns_of_a_run_from_a_dirty_checkout(
    tmp_path: Path, source: BenchSource, warned: str | None
) -> None:
    path = _fake_path(tmp_path, 1, "m", "--suite", "vigilance", source=source)
    out = CliRunner().invoke(app, ["report", str(path)])
    assert out.exit_code == 0, out.output
    warnings = [line for line in out.output.splitlines() if line.startswith("warning:")]
    assert warnings == (
        []
        if warned is None
        else [f"warning: {path} {warned}; its bench code is not a commit anyone can check out"]
    )


def test_report_warns_of_a_run_with_no_bench_source(tmp_path: Path) -> None:
    path = _fake_path(tmp_path, 1, "m", "--suite", "vigilance")
    result = RunResult.load(path)
    manifest = result.manifest.model_copy(update={"bench_source": None})
    path.write_text(result.model_copy(update={"manifest": manifest}).model_dump_json())
    out = CliRunner().invoke(app, ["report", str(path)])
    assert f"warning: {path} records no bench checkout" in out.output


@pytest.mark.parametrize("content", [None, "not json", '{"manifest": {}}'])
def test_report_names_an_unreadable_input_and_exits_2(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    out = CliRunner().invoke(app, ["report", str(path)])
    assert out.exit_code == 2, out.output
    assert f"cannot load {path}:" in out.output
    assert out.exception is None or isinstance(out.exception, SystemExit)


def test_versions_before_3_are_unbound_and_3_needs_a_protocol() -> None:
    for version in ("0", "1", "2"):
        assert HeadlineSet.model_validate(HISTORY[version]).protocol is None
    with pytest.raises(ValueError, match="protocol"):
        HeadlineSet(
            version="3", provisional=False, suites={"vigilance": FP}, reference_models=("a", "b")
        )
    with pytest.raises(ValueError, match="protocol"):
        HeadlineSet(
            version="3",
            provisional=False,
            suites={"vigilance": FP},
            reference_models=("a", "b"),
            protocol="9",
        )
    with pytest.raises(ValueError, match="no protocol"):
        HeadlineSet.model_validate({**HISTORY["2"], "protocol": "1"})


def test_an_off_protocol_suite_gets_no_headline() -> None:
    chosen = _set("vigilance").model_copy(update={"protocol": "1"})
    off = _departing(_pooled("m", "vigilance", 0.5), "max_tokens 16000, not 32000")
    h = headline("m@high", [off], chosen)
    assert h.mean is None and h.off_protocol == ("vigilance",)


def test_a_set_is_judged_by_the_protocol_it_names() -> None:  # R161
    both = {"1": (), "2": ("no reasoning level",)}
    suite = _pooled("m", "vigilance", 0.5).model_copy(
        update={"departures": both["2"], "departures_by_protocol": both}
    )
    on_1 = _set("vigilance").model_copy(update={"protocol": "1"})
    on_2 = _set("vigilance").model_copy(update={"protocol": "2"})
    assert headline("m@high", [suite], on_1).mean == pytest.approx(0.5)
    assert headline("m@high", [suite], on_2).off_protocol == ("vigilance",)


def test_an_unbound_set_ignores_departures() -> None:
    off = _departing(_pooled("m", "vigilance", 0.5), "max_tokens 16000, not 32000")
    assert headline("m@high", [off], _set("vigilance")).mean == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("chosen", "named"),
    [
        (None, load_set().protocol),
        (HeadlineSet.model_validate(HISTORY["4"]), "1"),
        (UNCHOSEN_SET, "2"),
    ],
)
def test_report_judges_each_suite_under_the_sets_protocol_else_the_newest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chosen: HeadlineSet | None, named: str
) -> None:  # R161: a set's named protocol (the shipped one's too); a set with none, the newest
    if chosen is not None:
        monkeypatch.setattr("denckring_bench.cli.headline.load_set", lambda: chosen)
    paths = [_fake_path(tmp_path, 1, "m", "--suite", "vigilance")]
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    assert re.search(rf"^vigilance seeds=1 .* protocol {named}$", out.output, re.MULTILINE)


def test_report_names_an_off_protocol_headline_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [_fake_path(tmp_path, 1, "m", "--suite", "vigilance", "--max-tokens", "16000")]
    [pooled] = pool([RunResult.load(p) for p in paths])
    chosen = HeadlineSet(
        version="3",
        provisional=False,
        suites={"vigilance": pooled.fingerprint},
        reference_models=("a", "b"),
        protocol="1",
    )
    monkeypatch.setattr("denckring_bench.cli.headline.load_set", lambda: chosen)
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    assert out.exit_code == 0, out.output
    assert "headline v3: none (off protocol: vigilance)" in out.output.splitlines()
    # The pooled line is judged under the loaded set's protocol, as its headline is (R161).
    assert re.search(
        r"^vigilance .* off protocol 1: max_tokens 16000, not 32000$", out.output, re.MULTILINE
    )


# --- per reasoning level (spec D15, R177) ----------------------------------------------------


def test_a_headline_is_per_subject() -> None:  # R177
    chosen = _set("vigilance")
    pooled = [_pooled("m", "vigilance", 0.2), _pooled("m", "vigilance", 0.6, level="medium")]
    assert headline("m@high", pooled, chosen).mean == pytest.approx(0.2)
    assert headline("m@medium", pooled, chosen).mean == pytest.approx(0.6)
    assert headline("m", pooled, chosen).missing == ("vigilance",)


def test_a_suite_missing_the_sets_protocol_is_refused_not_judged_by_another() -> None:
    chosen = _set("vigilance").model_copy(update={"protocol": "1"})
    partial = _pooled("m", "vigilance", 0.5).model_copy(
        update={"departures_by_protocol": {"2": ()}}
    )
    with pytest.raises(ValueError, match="protocol 1"):
        headline("m@high", [partial], chosen)


def test_a_pooled_suite_carries_every_protocols_departures() -> None:
    whole = _pooled("m", "vigilance", 0.5)
    for by in ({"2": ()}, {**whole.departures_by_protocol, "2": ("no reasoning level",)}):
        with pytest.raises(ValueError, match="departures"):
            PooledSuite.model_validate({**whole.model_dump(), "departures_by_protocol": by})


def test_the_criterion_is_applied_at_reasoning_high_only() -> None:  # R177
    pooled = [
        _pooled("a", "s", 0.6),
        _pooled("b", "s", 0.1),
        _pooled("a", "t", 0.6, level="medium"),
        _pooled("b", "t", 0.1, level="medium"),
    ]
    assert [v.label for v in criterion(pooled)] == ["s"]
    assert unjudged(pooled) == {}


def test_the_subjects_and_models_the_criterion_passes_by_are_named() -> None:  # R177
    pooled = [
        _pooled("a", "s", 0.6),
        _pooled("b", "s", 0.1),
        _pooled("b", "s", 0.1, level="low"),
        _pooled("c", "s", 0.3, level="medium"),
        _pooled("c", "t", 0.3, level="medium"),
    ]
    assert not_at_criterion_level(pooled) == {
        "b@low": "not pooled at reasoning high (R177)",
        "c@medium": "not pooled at reasoning high (R177)",
    }
    assert without_criterion_level(pooled) == ["c"]


def test_report_criterion_names_a_model_without_a_high_run(tmp_path: Path) -> None:  # R177
    paths = [
        _fake_path(tmp_path, 1, "a", "--suite", "vigilance"),
        _fake_path(tmp_path, 1, "b", "--suite", "vigilance"),
        _fake_path(tmp_path, 1, "c", "--suite", "vigilance", level="medium"),
    ]
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--criterion"])
    assert out.exit_code == 0, out.output
    lines = out.output.splitlines()
    assert "c@medium skipped: not pooled at reasoning high (R177)" in lines
    assert "c: no run at reasoning high; it leaves the reference set (R177)" in lines
    assert not any(line.startswith(("a@high skipped", "a: no run")) for line in lines)


def _as_gptoss(path: Path) -> Path:
    """`path` rewritten as a run of gpt-oss under protocol 1: an Ollama run of the gptoss family
    with `think` true and no recorded level, as those runs were saved (R168)."""
    loaded = RunResult.load(path)
    info = OllamaInfo(
        url="http://localhost:11434",
        server_version="0.12.0",
        model="gpt-oss:20b",
        digest="0" * 64,
        family="gptoss",
        parameter_size="20.9B",
        quantization_level="MXFP4",
        context_length=131072,
        capabilities=["completion", "thinking"],
        think=True,
        num_ctx=33024,
    )
    manifest = loaded.manifest.model_copy(
        update={
            "model_id": "gpt-oss:20b",
            "backend": Backend(name="ollama", seeded=True, ollama=info),
            "sampling": loaded.manifest.sampling.model_copy(
                update={"reasoning": None, "effort": None}
            ),
        }
    )
    path.write_text(loaded.model_copy(update={"manifest": manifest}).model_dump_json())
    return path


def test_report_names_the_level_and_judges_the_v3_line_under_protocol_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # R177, R161
    paths = [_as_gptoss(_fake_path(tmp_path, s, "g", "--suite", "vigilance")) for s in (1, 2)]
    [pooled] = pool([RunResult.load(p) for p in paths])
    chosen = HeadlineSet.model_validate(
        {**HISTORY["3"], "suites": {"vigilance": pooled.fingerprint}}
    )
    monkeypatch.setattr("denckring_bench.cli.headline.load_set", lambda: chosen)
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    assert out.exit_code == 0, out.output
    lines = out.output.splitlines()
    assert lines[0] == "model=gpt-oss:20b@medium"
    assert re.fullmatch(r"vigilance seeds=1,2 .* protocol 1", lines[1])
    assert re.fullmatch(r"headline v3: \d\.\d{3} \(\d\.\d{3}-\d\.\d{3}\)", lines[-2])
