"""Prices and cost (spec D15, R176)."""

from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from denckring_bench import prices
from denckring_bench.cli import app
from denckring_bench.manifest import RunResult
from denckring_bench.models import Backend, Completion
from denckring_bench.pooling import nearest_rank


def _price(**kw: object) -> prices.Price:
    base: dict[str, object] = {
        "backend": "anthropic",
        "model": "m",
        "since": date(2026, 1, 1),
        "input": 2.0,
        "output": 10.0,
        "cache_read": 0.2,
        "cache_write": 2.5,
        "source": "https://example.com",
    }
    return prices.Price(**{**base, **kw})  # type: ignore[arg-type]


def _completion(**kw: object) -> Completion:
    base: dict[str, object] = {
        "text": "t",
        "stop_reason": "end_turn",
        "refusal_category": None,
        "input_tokens": 1_000_000,
        "output_tokens": 100_000,
        "latency_s": 2.0,
        "model": "m",
    }
    return Completion(**{**base, **kw})  # type: ignore[arg-type]


def test_the_shipped_table_loads_and_prices_the_priority_models() -> None:
    table = prices.load()
    assert table.version == "1"
    for model in ("claude-sonnet-5-5", "claude-opus-5-5"):
        assert table.price("anthropic", model, date(2026, 10, 11)) is not None


@pytest.mark.parametrize(
    ("backend", "model"),
    [
        ("anthropic", "claude-sonnet-5-5"),
        ("anthropic", "claude-haiku-5-5"),
        ("openai", "gpt-6-luna"),
        ("mistral", "mistral-small-2603"),
    ],
)
def test_every_api_model_of_the_protocol_2_matrix_is_priced(backend: str, model: str) -> None:
    # The matrix ran on 2026-11-26 (headline "5"); a model with no price prints `cost n/a`.
    assert prices.load().price(backend, model, date(2026, 11, 26)) is not None


def test_gemini_3_1_flash_lite_is_priced_from_its_first_run() -> None:
    # Added for the Inkling/Flash-Lite round of 2026-12-03; unpriced, a run prints `cost n/a`.
    table = prices.load()
    assert table.price("gemini", "gemini-3.1-flash-lite", date(2026, 12, 3)) is not None
    assert table.price("gemini", "gemini-3.1-flash-lite", date(2026, 12, 2)) is None


def test_lookup_takes_the_latest_entry_not_after_the_date() -> None:
    old, new = _price(), _price(since=date(2027, 1, 1), input=4.0)
    table = prices.PriceTable(version="9", price_entries=(old, new))
    assert table.price("anthropic", "m", date(2026, 6, 1)) == old
    assert table.price("anthropic", "m", date(2027, 1, 1)) == new
    assert table.price("anthropic", "m", date(2025, 12, 31)) is None


def test_a_dated_snapshot_matches_its_entry_and_a_longer_entry_wins() -> None:
    short, long = _price(model="m"), _price(model="m-big", input=9.0)
    table = prices.PriceTable(version="9", price_entries=(short, long))
    on = date(2026, 6, 1)
    assert table.price("anthropic", "m-20260101", on) == short
    assert table.price("anthropic", "m-big-20260101", on) == long
    assert table.price("anthropic", "mx", on) is None
    assert table.price("openai", "m", on) is None


def test_anthropic_input_is_billed_in_full_beside_its_cache_tokens() -> None:
    # Anthropic's usage.input_tokens excludes cache_read_input_tokens and
    # cache_creation_input_tokens.
    c = _completion(cache_read_tokens=400_000, cache_write_tokens=100_000)
    # input 1M*2 + read 400k*0.2 + write 100k*2.5 + output 100k*10, per million
    assert prices.cost([c], _price()) == pytest.approx(2.0 + 0.08 + 0.25 + 1.0)
    assert prices.cost([c, c], _price()) == pytest.approx(2 * 3.33)


@pytest.mark.parametrize("backend", ["openai", "gemini"])
def test_openai_and_gemini_input_includes_cache_so_it_is_subtracted_once(backend: str) -> None:
    # OpenAI's input_tokens includes cached_tokens; Gemini's promptTokenCount includes
    # cachedContentTokenCount.
    c = _completion(cache_read_tokens=400_000)
    price = _price(backend=backend, cache_write=None)
    # input 600k*2 + read 400k*0.2 + output 100k*10, per million
    assert prices.cost([c], price) == pytest.approx(1.2 + 0.08 + 1.0)


def test_cost_without_cache_tokens_or_cache_prices() -> None:
    assert prices.cost([_completion()], _price()) == pytest.approx(2.0 + 1.0)
    free = _price(backend="openai", cache_read=None, cache_write=None)
    c = _completion(cache_read_tokens=1_000_000)
    assert prices.cost([c], free) == pytest.approx(1.0)


def test_nearest_rank() -> None:
    assert nearest_rank([], 0.95) is None
    assert nearest_rank([3.0], 0.95) == 3.0
    assert nearest_rank([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0
    assert nearest_rank([float(i) for i in range(1, 101)], 0.95) == 95.0


def _report(tmp_path: Path, backend: str, model: str, *, finish: bool = True) -> str:
    path = tmp_path / f"fake-{backend}.json"
    made = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", "--suite", "vigilance", "--out", str(path)]
    )
    assert made.exit_code == 0, made.output
    result = RunResult.load(path)
    manifest = result.manifest.model_copy(
        update={
            "backend": Backend(name=backend),  # type: ignore[arg-type]
            "model_id": model,
            "started_at": "2026-10-11T10:00:00+00:00",
            "finished_at": "2026-10-11T11:30:00+00:00" if finish else None,
        }
    )
    records = [
        r.model_copy(
            update={
                "completion": r.completion
                and r.completion.model_copy(
                    update={"latency_s": 2.0, "first_token_s": 0.5, "thinking_tokens": 7}
                )
            }
        )
        for r in result.records
    ]
    out = tmp_path / f"{backend}-edited.json"
    result.model_copy(update={"manifest": manifest, "records": records}).write(out)
    run = CliRunner().invoke(app, ["report", str(out)])
    assert run.exit_code == 0, run.output
    return run.output


def test_a_priced_model_prints_latency_thinking_and_cost(tmp_path: Path) -> None:
    out = _report(tmp_path, "anthropic", "claude-sonnet-5-5")
    assert "latency median=2.0s p95=2.0s" in out
    assert "first token median=0.5s" in out
    assert "thinking per answer=7" in out
    assert "cost=$" in out and "(prices v1)" in out
    assert "runs: 1, wall clock 1:30, cost=$" in out


def test_an_unpriced_model_prints_cost_na(tmp_path: Path) -> None:
    out = _report(tmp_path, "anthropic", "claude-nonesuch", finish=False)
    assert "cost n/a" in out and "wall clock" not in out
    assert "runs: 1, cost n/a" in out


def test_an_ollama_suite_prints_no_cost(tmp_path: Path) -> None:
    out = _report(tmp_path, "ollama", "gpt-oss:20b")
    assert "latency median=" in out
    assert "cost" not in out
