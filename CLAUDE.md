# denckring-bench

An LLM constraints benchmark built on the `denckring` library. The binding design authority is
`docs/specs/2026-09-07-constraints-benchmark-design.md`; read it before changing behaviour.

## Gate

Run all four; all must pass before a task is done:

```
uv run pytest -q
uv run mypy --strict src tests
uv run ruff check .
uv run ruff format --check .
```

## Toolchain

Python >=3.11, `uv`, `src/` layout, hatchling, Typer CLI, Pydantic v2, ruff (line length 100),
mypy strict. Tests never spend API money; `slow`, `gpu` and `live` markers are deselected by
default. The API key comes from direnv + `pass` (`.envrc`); never write a key into a file.

## Commits

End each commit with one trailer, `Assisted-by: Claude:<model-id>`. Never `Co-Authored-By:` or
`Claude-Session:`. Stage files by name, not `git add -A`. Commit `uv.lock`.

## TEMPORARY upstream source

`pyproject.toml` points `denckring` at `../denckring` via `[tool.uv.sources]` because the
templated prompt hints are on that repo's `feature/templated-prompt-hints` branch, not yet on
PyPI. Spec D1 requires the published package: replace it with the released PyPI version once
available.
