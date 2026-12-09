# Charts and the public repository (spec D21, R212-R213)

Spec: `docs/specs/2026-09-07-constraints-benchmark-design.md`, D21 (read R206-R213 first). The
user decided on 2026-12-09: the author is the handle `senzelden` everywhere, CI like the
`denckring` repository's, no local paths in tracked files, a `CITATION.cff`, charts of the
results, and a README rewrite.

## Global Constraints

- Gate, all four must pass: `uv run pytest -q`, `uv run mypy --strict src tests`,
  `uv run ruff check .`, `uv run ruff format --check .`. Line length 100.
- Commits end with exactly one trailer: `Assisted-by: Claude:<model-id>`. Never
  `Co-Authored-By:` or `Claude-Session:`. Stage files by name, never `git add -A`.
- No new runtime or dev dependency (R208, R212). Tests never spend API money, never read
  `runs/`, never touch the network. Build test runs with the existing fakes, as
  `tests/test_export.py` does.
- Every rule gets a test that fails without it (red-proof it by breaking the rule).
- Never edit `data/headline*.toml`, `data/protocol.toml`, prompt templates, snapshots or
  `frozen/`.

## Task 1: `charts.py`, export integration and `denckring-bench charts`

Files: new `src/denckring_bench/charts.py`, `src/denckring_bench/export.py`,
`src/denckring_bench/data/results-card.md`, `src/denckring_bench/cli.py`, new
`tests/test_charts.py`, `tests/test_export.py`.

The input is the dataset's own rows (`export.Dataset.headlines` and `.answers`, or the same rows
read back from an exported directory's `headlines.jsonl` and `answers.jsonl`). Read the row
shapes in `export.py` (`_answer`, the headline rows); `instance` is a JSON string whose `words`
key is a lipogram-length unit's target length.

### Drawing rules (all three charts)

- Hand-written SVG strings, no library. Deterministic: same rows, same bytes. Coordinates
  formatted with at most one decimal; no timestamps, no random ids.
- Transparent background (no surface rect), so the chart sits on GitHub's and Hugging Face's
  own page in either theme. Colours through CSS custom properties in one `<style>` element, with
  a `@media (prefers-color-scheme: dark)` block overriding them:

  | role | light | dark |
  |---|---|---|
  | primary ink (model names, titles) | `#191919` | `#efefef` |
  | secondary ink (ticks, axis titles, legend, notes) | `#666666` | `#9c9c9c` |
  | gridline (1px, solid) | `#e7e7e7` | `#303030` |
  | baseline / axis (1px) | `#c2c2c2` | `#474747` |
  | ring around dots (2px stroke) | `#ffffff` | `#191919` |
  | English series | `#257de0` | `#338ced` |
  | German series | `#f47230` | `#e76624` |

- Font `system-ui, -apple-system, "Segoe UI", sans-serif`; 13px labels, 15px semibold title,
  12px ticks with `font-variant-numeric: tabular-nums`. Text never wears a series colour; the
  coloured mark beside it carries identity.
- Every chart has a `<title>` and a `<desc>` (role="img", aria-labelledby), a legend whenever it
  shows both languages (a dot plus the words "English (headline set 5)" / "German (headline set
  1)", the set versions read from the rows' `headline_set`), and a `<title>` child on each data
  mark with its exact values (e.g. `gemini-3.1-flash-lite, English: 0.906 (0.882-0.929)`).
- Each data mark carries `data-model`, `data-lang` and `data-value` attributes (value as `repr`
  of the float), so tests can read the marks back.
- Model order everywhere: English headline mean descending; models without an English headline
  after, by German mean descending; ties by model id.
- Model labels are the exact `model_id`.

### The three charts

1. `headline.svg` (`headline_chart(headlines)`): width 760. One row per model (row height 34).
   Model names right-aligned in a left column. x axis 0 to 1, ticks at 0, 0.25, 0.5, 0.75, 1 with
   vertical hairline gridlines; axis title "Strict pass@1, mean over the five headline suites
   (95% bootstrap interval)". Per model and language: a 2px whisker from `low` to `high` and a
   dot (r 4.5, 2px ring) at `mean`; English 6px above the row centre, German 6px below. Chart
   title "denckring-bench, protocol 2". A model with only one language draws only that one.
2. `suites.svg` (`suite_heatmap(headlines)`): one panel per language present (English first),
   stacked, each titled "English, headline set 5" / "German, headline set 1". Rows: models;
   columns: the five suites in the order constraints-hard, lipograms, lipograms-length,
   chronogram, vigilance (labels without the `-de` suffix). Each cell (64x26, 2px gap, 4px
   corners) filled from the sequential blue ramp by `strict_pass_at_1`: steps
   `#cce3fd #b6d5f8 #9dc8f7 #84b9f3 #6aabf1 #519ced #338ced #257de0 #2370cd #1b64be #1757ac
   #0f4a96 #0e3d7e` mapped evenly over [0, 1] (the same ramp in both modes); the value printed
   in the cell with two decimals, in `#191919` on steps lighter than `#338ced` and `#ffffff`
   otherwise (fixed colours, not the theme ink). Cell `<title>`: model, suite, language, value,
   interval and units.
3. `lipogram-length.svg` (`length_ladder(answers, order)`): small multiples, one panel per model
   in the model order, 4 panels per row. Each panel: x positions for the target lengths present
   (75, 150, 300, 600, evenly spaced, labelled), y 0 to 1 (ticks 0, 0.5, 1, hairlines), one 2px
   line with dots per language. The value is the strict pass rate: of the answers rows of the
   suite `lipograms-length` (English) or `lipograms-length-de` (German) with `is_control` false,
   the share with `passed_strict` true, per `json.loads(instance)["words"]`. Title "Lipograms at
   length: strict pass rate by target word count".

`charts.draw(headlines, answers) -> dict[str, str]` returns the three files by name
(`headline.svg`, `suites.svg`, `lipogram-length.svg`); `charts.read(directory)` returns
(headlines, answers) from an exported dataset directory.

### Integration

- `export.write` writes `images/<name>` for each chart from `charts.draw(dataset.headlines,
  dataset.answers)`, inside the same atomic temp directory.
- `results-card.md` shows `![Headline per model and language](images/headline.svg)` at the top
  of its Headlines section, and its Files section lists `images/` (three charts drawn from the
  rows by `denckring-bench charts`).
- CLI: `denckring-bench charts DATASET --out DIR` reads an exported dataset directory and writes
  the three files into `DIR` (created if missing; the three files overwritten, nothing else
  touched). A directory without `headlines.jsonl` or `answers.jsonl` is an error: print
  `error: ...` and exit 2. On success print the three paths.

### Tests

- Each chart parses as XML (`xml.etree.ElementTree`), has `<title>` and `<desc>`, and is
  deterministic (two draws equal).
- Headline chart: for each model and language a dot whose `data-value` equals the row's `mean`
  and whose x position is the axis mapping of it; the rows' order is the stated order (include a
  model with German only, and a tie).
- Heatmap: one cell per (model, suite, language) with `data-value` equal to that suite's
  `strict_pass_at_1`, and the cell text colour rule (light step dark text, dark step white).
- Ladder: the rate per length equals the share computed by hand from fixture rows, controls
  excluded (a fixture with a control row that would change the rate if counted).
- Dark mode: the style has the `prefers-color-scheme: dark` block with every role overridden.
- Export: the dataset has `images/` with the three files, equal to `charts.draw` of its rows;
  the card references `images/headline.svg`; `denckring-bench charts` on an exported directory
  writes files byte-equal to the export's `images/`; a directory missing a table exits 2.

## Task 2: repository hygiene

Files: `pyproject.toml`, new `CITATION.cff`, new `.github/workflows/ci.yml`, new
`.github/dependabot.yml`, `docs/audits/2026-10-03-upstream-learnings.md`,
`tests/data/pre-repair-result.json`, `tests/data/pre-repair-result.reserialised.json` (and
whatever test reads them, if their bytes are pinned).

1. `pyproject.toml`: `authors = [{ name = "senzelden" }]` (no e-mail). Add `[project.urls]`:
   Repository `https://github.com/senzelden/denckring-bench`, Dataset
   `https://huggingface.co/datasets/dsenzel/denckring-bench-results`. `uv lock` if the lock
   changes (it should not), then commit `uv.lock` with it.
2. `CITATION.cff` (cff-version 1.2.0, type software): title "denckring-bench: an LLM benchmark
   for constrained writing, graded by deterministic checkers", message "If you use this
   benchmark or its results, please cite it.", authors `- alias: senzelden`, repository-code the
   GitHub URL, url the dataset URL, an abstract (two sentences: what it measures, and that every
   answer is graded by denckring's deterministic checkers, never by a model), keywords
   (llm-evaluation, benchmark, constrained writing, lipogram, instruction following, oulipo),
   license Apache-2.0, version from `pyproject.toml`. No e-mail, no full name. A test in a new
   `tests/test_citation.py` holds the version to `pyproject.toml`'s and asserts no `email`/
   `given-names`/`family-names` key (read it as text or with a tiny line parser; no YAML
   dependency).
3. `.github/workflows/ci.yml`, modelled on `/home/senzelden/code/denckring/.github/workflows/ci.yml`
   (read it; copy its style of a comment per job saying why it exists). Triggers
   `push` (branches-ignore `dependabot/**`) and `pull_request`, concurrency per ref,
   `UV_FROZEN: "1"`. Pin actions by commit SHA with the tag as a trailing comment, using the SHAs
   `denckring`'s `release.yml` already uses: `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7`,
   `astral-sh/setup-uv@c18668ad3cf93ea998bef934396af7bb5c839dc7 # v10.2.0`,
   `actions/upload-artifact@043fb46d1a93c77aae656e7c1c64a875d1fc6a0a # v7`. Jobs:
   - `lint`: `uv sync`, `uv run ruff check .`, `uv run ruff format --check .`.
   - `typecheck`: `uv run mypy --strict src tests`.
   - `test`: matrix `ubuntu-latest` x Python 3.11, 3.12, 3.13, 3.14, plus `macos-latest` and
     `windows-latest` on 3.13 (`fail-fast: false`); `uv run pytest -q`.
   - `smoke`: the README's offline quick start, `uv run denckring-bench run --fake --seed 1
     --suite lipograms --out-dir "$RUNNER_TEMP/smoke"` (check the real flag name in `cli.py`) and
     `uv run denckring-bench report` on its output.
   - `build`: `uv build`, `uvx twine@7.0.0 check dist/*`, upload the dist as an artifact.
   No secrets, no paid calls, `permissions: contents: read` at the top.
4. `.github/dependabot.yml`: monthly, grouped, for `github-actions` and `uv`, like
   `denckring`'s (shorter comment).
5. Local paths: no tracked file outside `uv.lock` may contain `/home/`. Replace
   `/home/senzelden/code/denckring` in the audit with "a local `denckring` checkout", and in the
   two fixtures with `file:///path/to/denckring`. If a test pins those fixtures' bytes or a digest
   of them, update the pin in the same commit and say so in the report. Add
   `tests/test_hygiene.py`: no tracked text file (from `git ls-files`, skip when not in a git
   checkout) contains `/home/` or `/Users/`, and none names an e-mail address other than
   `noreply` ones (a simple regex); `uv.lock` excluded.
6. Run the gate in a fresh clone too (`git clone . "$TMPDIR/fresh" && cd "$TMPDIR/fresh" && uv
   sync && uv run pytest -q`) to catch tests that depend on git-ignored files (`runs/`, `.venv`
   state, local paths); report the result.

## Task 3 (controller): charts rendered, README, docs

Not for an implementer. Export the trial dataset, draw the charts, render them in a browser in
light and dark mode and fix what looks wrong; commit `docs/img/*.svg`; rewrite the README
(badges, the headline chart on top, one concrete task with a passing and a failing answer, then
the existing content tightened); `docs/usage.md` gains `charts`; CLAUDE.md and the roadmap name
the charts and the CI. The push, the upload and the visibility change wait for the user's yes.
