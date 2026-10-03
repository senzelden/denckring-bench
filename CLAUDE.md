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
`src/denckring_bench/data/prompt_omissions.toml`. The vigilance suite (spec D11 §3) reads six of
those templates (`vigilance.ROWS`): editing one of them bumps `VIGILANCE_TEMPLATE_VERSION` along
with `PROMPT_TEMPLATE_VERSION`, as does changing the suite's draw constants
(`vigilance.constants()`), and appends to `tests/data/vigilance-snapshot.json`'s history.
If `denckring` is ever pointed at a checkout again, a live run refuses to start without
`--allow-unreleased-upstream` (ruling R26), and every run records the direct URL, `HEAD` and a
dirty flag in the manifest's `upstream_source` (`src/denckring_bench/upstream.py`).

The D11 suites each have their own text, version and snapshot, with an append-only history:
bump the version and append, never rewrite. Each suite's constants include the everyday
lexicon's SHA-256, so new upstream word data fails its snapshot too.
- Length ladder: `src/denckring_bench/data/lipograms-length.en.toml`,
  `LIPOGRAM_LENGTH_TEMPLATE_VERSION` (with its ceiling feedback and `lipograms.length_constants()`),
  `tests/data/lipogram-length-snapshot.json`.
- Chronograms: `src/denckring_bench/data/chronograms.en.toml`, `CHRONOGRAM_TEMPLATE_VERSION`
  (with `chronograms.constants()`), `tests/data/chronogram-snapshot.json`.
- Vigilance: no file of its own (above); `VIGILANCE_TEMPLATE_VERSION`,
  `tests/data/vigilance-snapshot.json`.
- Turns: `src/denckring_bench/data/turns.en.toml`, `TURNS_TEMPLATE_VERSION` (with
  `turns.constants()` and `TURN_PLACEHOLDER`, which replay also sends, R135),
  `tests/data/turns-snapshot.json`.
- Positions: `src/denckring_bench/data/positions.en.toml`, `POSITIONS_TEMPLATE_VERSION` (with
  `positions.constants()`), `tests/data/positions-snapshot.json`.
- Feedback modes: the `count` and `blind` text (`prompts._FEEDBACK_MODES`),
  `FEEDBACK_MODE_TEMPLATE_VERSION`, pinned with rendered examples in
  `tests/test_feedback_modes.py`.

## Upstream internals in use

The bench imports `Lang`, `Meta`, `get` and `all_procedures` from `denckring` itself (in
`denckring.__all__` since 0.3.1) and `get_pack` from `denckring.lang` (in its `__all__`). Beyond
those it imports `denckring.core.errors` (`InvalidParams`, `MissingCapability`,
`UnknownLanguage`, `UnknownProcedure`), `denckring.eval.harness` (`golden_cases`,
`unmet_requirements`, `GoldenCase`) and, in tests only, `denckring.core.text` (`_CLAUSE_BREAK`,
so the clause guard follows the checker's real marks). None of these three is a published API, so
re-check every one of them against each upstream release before bumping the pin
(`grep -rn "from denckring\." src tests`). A new release may also
change a checker the templates were written for: rerun the gate, which runs the template guards.

The bench also relies on behaviour no API promises: `Procedure.params_model()` field defaults,
where a default of `None` means the checker infers the parameter from the text
(`composition.inferred_params`); `LanguagePack.nouns()` (the N+7 dictionary, `transforms.py`);
`meta.languages` and `meta.requires` (`transforms.transform_rows`); and two `Report.metrics`
keys. `letters` (`letters.LETTERS_METRIC`) is every letter metric's letter count;
`tests/test_letters.py` holds it to the checker. `total` is the chronogram's sum, which
`manifest._distance` reads; `tests/test_chronograms.py` holds it.

The transform templates are in `src/denckring_bench/data/transforms.en.toml`, versioned by
`TRANSFORM_TEMPLATE_VERSION` and held to their checkers by the same guards (spec D9); the committed
snapshot `tests/data/transform-snapshot.json` pins the draws and prompts to that version. A release
may also change which composite pairs compose: regenerate the composition exclusions with
`uv run python -m denckring_bench.composition` (the pair-share pins in `tests/test_composition.py`
fail on checker changes), then bump `COMPOSITE_DRAW_VERSION` if
`tests/data/composite-snapshot.json` changes.

The lipogram template is in `src/denckring_bench/data/lipograms.en.toml`, versioned by
`LIPOGRAM_TEMPLATE_VERSION` and held to `consonantal_lipogram` by the same guards (spec D10); the
snapshot `tests/data/lipogram-snapshot.json` pins the draws and prompts to that version, and its
drawing constants include a digest of the everyday lexicon, so new upstream word data fails it
too: bump the version and append to the snapshot history, never rewrite it.

The positions template is in `src/denckring_bench/data/positions.en.toml`, versioned by
`POSITIONS_TEMPLATE_VERSION`, held to `telestich` and `acrostic` by the same guards (spec D11 §6)
and pinned by `tests/data/positions-snapshot.json`. Its word rule is `LanguagePack.word_spans`',
which no API promises, so re-check the template's claims against each release.

The chronogram template states what `chronogram` counts (ruling R102): the seven numerals
added, never subtracted, over `letter_spans` with `fold_diacritics` on by default (case and
accents folded), digits no letters. No API promises any of this. `tests/test_chronograms.py`
holds each claim; re-read the template against each release.

The `violation.rule` strings are not a published API either. `src/denckring_bench/data/
failure_classes.toml` maps every rule a row can emit to a failure class (spec D5; ruling R71):
the pool's, the transform rows', and the rows of the lipogram, chronogram, vigilance, turns and
positions suites. It also maps the bench's own `below_word_floor` and `above_word_ceiling`.
Re-check it per release. Some suites also count violations by rule string:
- the lipogram suite's `mean_forbidden_hits` counts `forbidden_letter`
  (`lipograms.FORBIDDEN_LETTER`);
- the vigilance letter rows' metrics count `foreign_vowel`, `letter_outside_bank` and
  `tall_or_deep_letter` (`vigilance.LETTER_ROWS`), each held to its row's checker by
  `tests/test_vigilance.py`.

`tests/test_taxonomy.py` scans the installed checkers' source and names any unmapped or stale
rule, and stops on a rule built in a way the scan cannot follow
(`src/denckring_bench/taxonomy.py`).
