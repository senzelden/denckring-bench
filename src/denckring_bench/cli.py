"""Command-line interface."""

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import denckring
import typer

from denckring_bench import __version__
from denckring_bench.fakes import golden_fake
from denckring_bench.manifest import RunResult
from denckring_bench.mint import mintable_pool
from denckring_bench.models import AnthropicModel, Model, SamplingParams
from denckring_bench.run import Origin, plan_instances, run

app = typer.Typer(help="denckring-bench: an LLM constraints benchmark.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """denckring-bench command group."""


@app.command()
def version() -> None:
    """Print the bench and denckring versions."""
    typer.echo(f"denckring-bench {__version__}")
    typer.echo(f"denckring {denckring.__version__}")


@app.command()
def pool(lang: Annotated[str, typer.Option(help="Language code.")] = "en") -> None:
    """List the eligible Phase 1 rows and the exclusions, grouped by reason."""
    eligible, excluded = mintable_pool(lang)  # type: ignore[arg-type]
    typer.echo(f"eligible: {len(eligible)}")
    for row in eligible:
        typer.echo(f"  {row.procedure_id}{' [external proof]' if row.external_proof else ''}")
    by_reason: dict[str, list[str]] = {}
    for exclusion in excluded:
        by_reason.setdefault(exclusion.reason, []).append(exclusion.procedure_id)
    typer.echo(f"excluded: {len(excluded)}")
    for reason, ids in sorted(by_reason.items()):
        typer.echo(f"  {reason} ({len(ids)})")
        for pid in sorted(ids):
            typer.echo(f"    {pid}")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _default_out(model_id: str, seed: int) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)
    return Path("runs") / f"{stamp}-{safe}-seed{seed}.json"


@app.command(name="run")
def run_command(
    seed: Annotated[int, typer.Option(help="Run seed; runs are only comparable with one.")],
    model: Annotated[str, typer.Option(help="Anthropic model id.")] = "claude-sonnet-5-5",
    n: Annotated[int, typer.Option(min=1, help="Instances minted per row.")] = 1,
    lang: Annotated[str, typer.Option(help="Language code.")] = "en",
    limit: Annotated[
        int | None, typer.Option(min=1, help="Run only the first N instances.")
    ] = None,
    effort: Annotated[str | None, typer.Option(help="low, medium, high, xhigh or max.")] = None,
    max_tokens: Annotated[int, typer.Option(min=1)] = 16000,
    fake: Annotated[bool, typer.Option(help="Use the offline golden fake, no API calls.")] = False,
    fixture_params: Annotated[
        bool, typer.Option(help="Use the golden cases' fixture instances instead of minting.")
    ] = False,
    out: Annotated[Path | None, typer.Option(help="Result JSON path.")] = None,
) -> None:
    """Run the benchmark and write the result JSON. Without --fake this spends API money."""
    if effort not in (None, "low", "medium", "high", "xhigh", "max"):
        raise typer.BadParameter("must be low, medium, high, xhigh or max", param_hint="--effort")
    params = SamplingParams(max_tokens=max_tokens, effort=effort)  # type: ignore[arg-type]
    origin: Origin = "fixture" if fixture_params else "minted"
    rows, excluded = mintable_pool(lang)  # type: ignore[arg-type]
    plan = plan_instances(rows, lang=lang, seed=seed, n=n, origin=origin)  # type: ignore[arg-type]
    if limit is not None:
        plan = plan[:limit]
    client: Model
    if fake:
        client = golden_fake(plan)
    else:
        client = AnthropicModel(model)
        typer.echo(f"planned: {len(plan)} instances against {model} (real API calls)")
    result = run(
        rows,
        client,
        params,
        lang=lang,  # type: ignore[arg-type]
        seed=seed,
        n=n,
        origin=origin,
        limit=limit,
        excluded=excluded,
    )
    path = out if out is not None else _default_out(client.id, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.write(path)
    _summary(result, path)


def _summary(result: RunResult, path: Path) -> None:
    agg = result.aggregates
    typer.echo(
        f"instances={agg.instances} scored={agg.scored} pass@1={_pct(agg.pass_at_1)} "
        f"pass@1 strict={_pct(agg.pass_at_1_strict)} score@1={_pct(agg.score_at_1)} "
        f"extraction failure rate={_pct(agg.extraction_failure_rate)}"
    )
    typer.echo(f"wrote {path}")
