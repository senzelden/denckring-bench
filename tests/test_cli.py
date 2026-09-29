import denckring
from typer.testing import CliRunner

from denckring_bench.cli import app


def test_version_prints_bench_and_denckring_versions() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert denckring.__version__ in result.output
