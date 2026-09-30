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

## Upstream dependency

`denckring[en]` is the released package from PyPI, pinned exactly in `pyproject.toml` (spec D1).
The prompt templates are the bench's own, in `src/denckring_bench/data/prompts.en.toml` (spec
D6), not denckring's catalogue hints: editing one bumps `PROMPT_TEMPLATE_VERSION` (a test pins it
to the templates' hash), and the guards in `tests/test_templates.py` hold each template to its
checker, including that every checker parameter is stated or listed with a reason in
`src/denckring_bench/data/prompt_omissions.toml`. If `denckring` is ever pointed at a checkout again, a live run refuses to start without
`--allow-unreleased-upstream` (ruling R26), and every run records the direct URL, `HEAD` and a
dirty flag in the manifest's `upstream_source` (`src/denckring_bench/upstream.py`).

## Upstream internals in use

Beyond `denckring.__all__`, the bench imports `denckring.core.protocol` (`Lang`, `Meta`),
`denckring.core.registry` (`get`, `all_procedures`), `denckring.core.errors` (`InvalidParams`,
`MissingCapability`, `UnknownLanguage`), `denckring.eval.harness` (`golden_cases`,
`unmet_requirements`, `GoldenCase`), `denckring.lang` (`get_pack`) and, in tests only,
`denckring.core.text` (`_CLAUSE_BREAK`, so the clause guard follows the checker's real marks).
None of these is a published API, so re-check every one of them against each upstream release
before bumping the pin (`grep -rn "from denckring\." src tests`). A new release may also change
a checker the templates were written for: rerun the gate, which runs the template guards.

The `violation.rule` strings are not a published API either. `src/denckring_bench/data/
failure_classes.toml` maps every rule a pool row can emit to a failure class (spec D5); re-check
it per release. `tests/test_taxonomy.py` scans the installed checkers' source and names any
unmapped or stale rule, and stops on a rule built in a way the scan cannot follow
(`src/denckring_bench/taxonomy.py`).
