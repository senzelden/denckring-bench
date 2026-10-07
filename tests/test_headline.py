"""The headline and the selection criterion (spec D13, rulings R156-R158): the seeded bootstrap,
`headline`, `criterion` and what `report` prints of them. No network."""

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from denckring_bench.cli import app
from denckring_bench.headline import (
    HEADLINE_VERSION,
    HeadlineSet,
    criterion,
    headline,
    load_set,
    unjudged,
)
from denckring_bench.manifest import Aggregates, RunResult
from denckring_bench.pooling import PooledSuite
from denckring_bench.stats import bootstrap_mean_interval, wilson_interval

#: Every headline version's set as it was chosen: a new set is a new version, and a version's
#: suites never change (spec D13, R158). Append; never rewrite.
HISTORY: dict[str, tuple[bool, tuple[str, ...], tuple[str, ...]]] = {
    "0": (True, (), ()),
}


def _pooled(
    model: str, label: str, rate: float, n: int = 100, refusal: float | None = 0.0
) -> PooledSuite:
    hits = round(rate * n)
    units = [True] * hits + [False] * (n - hits)
    wilson = wilson_interval(hits, n)
    return PooledSuite(
        model_id=model,
        label=label,
        seeds=(1,),
        aggregates=Aggregates.from_records([]).model_copy(update={"refusal_rate": refusal}),
        units=units,
        strict=hits / n if n else None,
        strict_low=None if wilson is None else wilson[0],
        strict_high=None if wilson is None else wilson[1],
        per_seed_strict={1: hits / n if n else None},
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
    assert load_set().suites == ()


def test_the_shipped_set_is_its_versions_recorded_set() -> None:
    chosen = load_set()
    assert chosen.version == HEADLINE_VERSION
    assert HISTORY[chosen.version] == (
        chosen.provisional,
        chosen.suites,
        chosen.reference_models,
    )


def test_only_version_0_has_no_suites() -> None:
    with pytest.raises(ValueError):
        HeadlineSet(version="1", provisional=True, suites=(), reference_models=())
    with pytest.raises(ValueError):
        HeadlineSet(version="0", provisional=True, suites=("x",), reference_models=())


# --- the headline ---------------------------------------------------------------------------


def test_the_headline_is_the_mean_of_the_sets_suites_only() -> None:
    chosen = HeadlineSet(version="1", provisional=True, suites=("x", "y"), reference_models=())
    pooled = [_pooled("m", "x", 0.2), _pooled("m", "y", 0.6), _pooled("m", "z", 1.0)]
    h = headline("m", pooled, chosen)
    assert h.mean == pytest.approx(0.4) and h.missing == ()
    assert h.low is not None and h.high is not None and h.low < 0.4 < h.high
    assert (h.version, h.provisional) == ("1", True)


def test_the_headline_reads_only_its_models_suites() -> None:
    chosen = HeadlineSet(version="1", provisional=False, suites=("x",), reference_models=())
    pooled = [_pooled("other", "x", 1.0), _pooled("m", "x", 0.2)]
    assert headline("m", pooled, chosen).mean == pytest.approx(0.2)


def test_a_model_missing_a_headline_suite_gets_no_number() -> None:  # Review Focus 3
    chosen = HeadlineSet(version="1", provisional=True, suites=("x", "y"), reference_models=())
    h = headline("m", [_pooled("m", "x", 0.2)], chosen)
    assert h.mean is None and h.missing == ("y",)
    assert h.low is None and h.high is None


def test_a_headline_suite_with_no_units_counts_as_missing() -> None:
    chosen = HeadlineSet(version="1", provisional=True, suites=("x", "y"), reference_models=())
    h = headline("m", [_pooled("m", "x", 0.2), _pooled("m", "y", 0.0, n=0)], chosen)
    assert h.mean is None and h.missing == ("y",)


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
        HeadlineSet(
            version="1",
            provisional=True,
            suites=("vigilance", "transforms-easy"),
            reference_models=(),
        )


# --- the report command ---------------------------------------------------------------------


def _fake_path(tmp_path: Path, seed: int, model: str, *args: str) -> Path:
    """A real result file, written by `run --fake` with `args`, under the model id `model`."""
    name = re.sub(r"[^A-Za-z0-9]+", "_", " ".join(args)) or "default"
    out = tmp_path / f"{model}-{name}-seed{seed}.json"
    raw = tmp_path / f"raw-{name}-seed{seed}.json"
    if not raw.exists():
        argv = ["run", "--fake", "--seed", str(seed), *args, "--out", str(raw)]
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, result.output
    loaded = RunResult.load(raw)
    renamed = loaded.model_copy(
        update={"manifest": loaded.manifest.model_copy(update={"model_id": model})}
    )
    out.write_text(renamed.model_dump_json(), encoding="utf-8")
    return out


def test_report_says_the_headline_is_not_yet_chosen(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, s, "m", "--suite", "vigilance") for s in (1, 2)]
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    assert out.exit_code == 0, out.output
    assert out.output.splitlines()[-1] == "headline: not yet chosen (spec D13, R158)"
    assert "criterion" not in out.output


def test_report_prints_a_headline_after_each_models_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chosen = HeadlineSet(
        version="1", provisional=True, suites=("vigilance",), reference_models=("a", "b")
    )
    monkeypatch.setattr("denckring_bench.cli.headline.load_set", lambda: chosen)
    paths = [_fake_path(tmp_path, 1, m, "--suite", "vigilance") for m in ("a", "b")]
    paths.append(_fake_path(tmp_path, 1, "c", "--suite", "turns"))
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


def test_report_criterion_prints_one_line_per_label_and_the_skipped(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, 1, m, "--suite", "vigilance") for m in ("a", "b")]
    paths.append(_fake_path(tmp_path, 1, "a", "--suite", "turns"))
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--criterion"])
    assert out.exit_code == 0, out.output
    assert re.search(
        r"^vigilance refusal=(ok|NO) headroom=(ok|NO) floor=(ok|NO) separates=(ok|NO) -> "
        r"(enters|stays out)$",
        out.output,
        re.MULTILINE,
    )
    assert "turns skipped: pooled for 1 model (a); the criterion needs at least 2" in out.output


def test_report_writes_the_headline_beside_the_pooled_suites(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, 1, "m", "--suite", "vigilance")]
    target = tmp_path / "pooled.json"
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--out", str(target)])
    assert out.exit_code == 0, out.output
    data = json.loads(target.read_text(encoding="utf-8"))
    assert HeadlineSet.model_validate(data["headline_set"]) == load_set()
    assert data["headlines"] == []  # version "0" scores nobody


@pytest.mark.parametrize("content", [None, "not json", '{"manifest": {}}'])
def test_report_names_an_unreadable_input_and_exits_2(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    out = CliRunner().invoke(app, ["report", str(path)])
    assert out.exit_code == 2, out.output
    assert f"cannot load {path}:" in out.output
    assert out.exception is None or isinstance(out.exception, SystemExit)
