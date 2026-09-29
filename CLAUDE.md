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

`pyproject.toml` points `denckring` at `../denckring` and `denckring-en-data` at
`../denckring/packages/denckring-en-data` via `[tool.uv.sources]`, because the templated prompt
hints are on that repo's `feature/templated-prompt-hints` branch, not yet on PyPI. Both sources
are `editable = true`: `denckring-en-data` declares its own workspace source for `denckring`
(editable), and a non-editable path source for `denckring` made uv reject the lock as
conflicting URLs. Spec D1 requires the published package: drop both sources and depend on the
released `denckring[en]==<version>` from PyPI once available.

While those sources are in place, a live run refuses to start unless given
`--allow-unreleased-upstream` (ruling R26): `denckring.__version__` names a release the code is
not. Every run, fake or live, records the direct URL, the checkout's `HEAD` and a dirty flag in
the manifest's `upstream_source` (`src/denckring_bench/upstream.py`). Commit upstream before a
live run, so `dirty` is false and `HEAD` names the code measured.

## Upstream internals in use

Beyond `denckring.__all__`, the bench imports `denckring.core.hints` (`placeholders`),
`denckring.eval.harness` (`golden_cases`, `unmet_requirements`, `GoldenCase`),
`denckring.core.registry`, `denckring.core.errors`, `denckring.core.protocol` (`Lang`, `Meta`)
and `denckring.lang` (`get_pack`). None of these is a published API, so re-check every one of
them against each upstream release before bumping the pin (`grep -rn "from denckring\." src tests`).
