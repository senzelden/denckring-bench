"""Command-line interface."""

import denckring
import typer

from denckring_bench import __version__

app = typer.Typer(help="denckring-bench: an LLM constraints benchmark.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """denckring-bench command group."""


@app.command()
def version() -> None:
    """Print the bench and denckring versions."""
    typer.echo(f"denckring-bench {__version__}")
    typer.echo(f"denckring {denckring.__version__}")
