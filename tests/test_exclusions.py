"""Per-provider exclusions (spec D14, ruling R164): `exclusions`, `run` and `report`."""

import re
from pathlib import Path
from typing import get_args

import pytest
from typer.testing import CliRunner

from denckring_bench.cli import app
from denckring_bench.exclusions import load, reason
from denckring_bench.headline import HeadlineSet
from denckring_bench.manifest import RunResult
from denckring_bench.models import ANTHROPIC_BACKEND, FAKE_BACKEND, Backend
from denckring_bench.pooling import SUITE_LABELS, label_of, suite_label


def test_the_shipped_exclusions() -> None:
    assert set(load()) == {"anthropic"}
    assert set(load()["anthropic"]) == {"positions", "transforms-easy", "transforms-hard"}
    assert reason("anthropic", "vigilance") is None and reason("ollama", "positions") is None


def test_every_excluded_label_and_backend_is_known() -> None:
    for backend, labels in load().items():
        assert backend in get_args(Backend.model_fields["name"].annotation)
        assert set(labels) <= SUITE_LABELS


def test_label_of_agrees_with_suite_label(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--out", str(out)])
    assert result.exit_code == 0, result.output
    m = RunResult.load(out).manifest
    cases: list[dict[str, object]] = [
        {},
        {"level": "hard"},
        {"compose": 2, "level": "hard"},
        {"suite": "transforms"},
        {"suite": "lipograms"},
        {"suite": "lipograms", "lipogram_ladder": "length"},
        {"suite": "chronogram"},
        {"suite": "vigilance"},
        {"suite": "turns"},
        {"suite": "positions"},
    ]
    for update in cases:
        got = m.model_copy(update=update)
        for lang in ("en", "de"):
            got = got.model_copy(update={"lang": lang})
            assert label_of(
                got.suite, got.level, got.compose, got.lipogram_ladder, got.lang
            ) == suite_label(got)


def test_run_refuses_an_excluded_suite_on_its_backend(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    result = CliRunner().invoke(
        app, ["run", "--seed", "1", "--suite", "positions", "--n", "1", "--out", str(out)]
    )
    assert result.exit_code == 2 and "excluded on anthropic" in result.output
    assert not out.exists()


def test_a_headline_set_cannot_hold_an_excluded_suite() -> None:
    with pytest.raises(ValueError, match="excluded"):
        HeadlineSet(
            version="3",
            provisional=False,
            suites={"positions": "0123456789abcdef"},
            reference_models=("a", "b"),
            protocol="1",
        )


def _run_file(tmp_path: Path, model: str, backend: Backend, *args: str) -> Path:
    """A fake run of `args`, its manifest rewritten to `model` on `backend`."""
    out = tmp_path / f"{model}-{'-'.join(args)}.json"
    result = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", *args, "--n", "1", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    loaded = RunResult.load(out)
    manifest = loaded.manifest.model_copy(update={"model_id": model, "backend": backend})
    out.write_text(
        loaded.model_copy(update={"manifest": manifest}).model_dump_json(), encoding="utf-8"
    )
    return out


def test_report_names_excluded_suites_a_model_has_no_result_for(tmp_path: Path) -> None:
    path = _run_file(tmp_path, "sonnet", ANTHROPIC_BACKEND, "--suite", "vigilance")
    out = CliRunner().invoke(app, ["report", str(path)])
    assert out.exit_code == 0, out.output
    lines = out.output.splitlines()
    assert (
        "positions: not run on anthropic, refused by the provider's classifier "
        "(D13: 27 of 40 on the v2 targets, 4 of 12 on v3)"
    ) in lines
    assert (
        "transforms-easy: not run on anthropic, refused by the provider's classifier "
        "(D9, R155)" in lines
    )


def test_a_fake_backend_has_no_not_run_lines(tmp_path: Path) -> None:
    path = _run_file(tmp_path, "m", FAKE_BACKEND, "--suite", "vigilance")
    out = CliRunner().invoke(app, ["report", str(path)])
    assert "not run on" not in out.output


def test_an_allowed_excluded_run_pools_like_any_other(tmp_path: Path) -> None:
    path = _run_file(tmp_path, "sonnet", ANTHROPIC_BACKEND, "--suite", "positions")
    out = CliRunner().invoke(app, ["report", str(path)])
    assert out.exit_code == 0, out.output
    assert re.search(r"^positions seeds=1 ", out.output, re.MULTILINE)
    assert "positions: not run" not in out.output
