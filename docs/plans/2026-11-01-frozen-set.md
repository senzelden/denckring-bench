# Frozen set and outside scoring (spec D19, R202-R204) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** the supervocalic prompts say what the checker accepts (R202); the headline suites'
instances of seeds 1-3, English and German, are committed as a frozen, versioned set (R203); and
`denckring-bench score` grades answers from any harness against it (R204).

**Architecture:** the frozen set is built by the same planning and prompt code a run uses
(`run.select_rows`, `run.plan_instances`, the first prompt `run` sends), so a frozen instance
and its minted twin share one `unit_key` (`pooling.instance_key`). `score` re-mints the plan,
checks it against the frozen file and drives the ordinary `run.run` with a `Model` that replies
from an answers file, so its output is an ordinary `RunResult` that `report` reads.

**Tech Stack:** Python 3.11+, uv, pytest, mypy strict, ruff; denckring 0.6.0 (unchanged pin).

**Spec:** `docs/specs/2026-09-07-constraints-benchmark-design.md`, D19 (R202-R204).

## Global Constraints

- Gate: `uv run pytest -q`, `uv run mypy --strict src tests`, `uv run ruff check .`,
  `uv run ruff format --check .` all pass at the end of every task. The full pytest run takes
  about 7 minutes; run the files you touch first, the full gate once per task.
- Commits end with exactly one trailer `Assisted-by: Claude:<model-id>`; never
  `Co-Authored-By:`. Stage files by name, never `git add -A`. The repo root holds
  untracked placeholder files (`.bashrc`, `.gitconfig`, `.claude/`, `.idea`, ...): never stage
  them.
- Tests never call a model or spend money. No `rm -rf`.
- Every new test is red-proofed: break the rule it guards, see it fail, restore.
- Version tables are append-only (CLAUDE.md): bump versions, never rewrite a recorded one.
- Work on branch `frozen-set` (create it from `main`).

## Task 1: supervocalic prompts (R202)

**Files:** `src/denckring_bench/data/prompts.en.toml`, `src/denckring_bench/data/prompts.de.toml`,
`src/denckring_bench/prompts.py` (versions), `src/denckring_bench/data/levels.toml` (the row's
`reason`), plus whatever tests pin the template hash or a rendered supervocalic prompt
(`tests/test_templates.py`, `tests/test_german_claims.py`, any prompt-reproduction test).

- English text becomes:
  `Write a string of letters, as one word or several, in which each of a, e, i, o and u appears exactly once in the whole text; it need not be a real word.`
- German text becomes (keep the fold sentence verbatim):
  `Schreibe eine Buchstabenfolge, als ein Wort oder mehrere, in der jeder der Vokale a, e, i, o und u im ganzen Text genau einmal vorkommt; sie muss kein echtes Wort sein. Groß- und Kleinschreibung spielen keine Rolle; ä zählt als a, ö als o, ü als u und ß als ss.`
- `PROMPT_TEMPLATE_VERSION` "5" -> "6"; `PROMPT_TEMPLATE_VERSIONS["de"]` "1" -> "2". Follow the
  existing pattern for how the template-hash pin test records a new version (append, do not
  rewrite history).
- `levels.toml` `[rows.supervocalic] reason`: "Letters, as one word or several, with each vowel
  exactly once." This changes `levels_version`; follow what tests require.
- Snapshot files under `tests/data/` that embed `prompt_template_version` or rendered pool
  prompts: append new history entries per their existing convention, never rewrite old ones.
  Supervocalic is not a vigilance row (`vigilance.ROWS`), so `VIGILANCE_TEMPLATE_VERSION` does
  not move unless a test shows the vigilance constants include the prompt version.
- Headline "4"'s committed fingerprints stay as they are. If a test asserts that today's code
  reproduces headline 4's fingerprints, stop and report it rather than editing the headline.
- New test: the rendered English and German supervocalic prompts contain the "not a real
  word" clause (red-proof by reverting the text).

## Task 2: the frozen set (R203)

**Files:** create `src/denckring_bench/frozen.py`, `tests/test_frozen.py`; modify
`src/denckring_bench/cli.py` (`freeze` command); create `frozen/v1/*.jsonl` and
`frozen/v1/manifest.json` by running the command; make sure hatchling's build doesn't need them
(they are data at the repo root, not package data).

- `FROZEN_VERSION = "1"`, `FROZEN_SEEDS = (1, 2, 3)`, and a table `FROZEN_SUITES` of the ten
  labels with their run arguments (suite, ladder, level, n): constraints `hard` n 1; lipograms
  size ladder n 9; lipograms length ladder n 9; chronogram n 18; vigilance n 6; each for `en`
  and `de`. Labels come from `pooling.label_of`, never typed by hand beyond the table keys (a
  test asserts the key equals `label_of(...)` of its arguments).
- A frozen item (Pydantic, frozen): `unit_key`, `label`, `lang`, `seed`, `index`, `instance`
  (the `Instance`), `prompt`. Build it with the same calls `run_command`/`run.run` use to plan
  (`select_rows`, `plan_instances`, origin `minted`) and to render the first prompt. Find the
  exact first-prompt function `run` uses for each suite (it may differ per suite; do not assume
  `render_prompt`).
- Line format: one JSON object per line, `json.dumps(..., ensure_ascii=False, sort_keys=True)`,
  `\n`-terminated, UTF-8. Files are written in seed then plan order.
- `manifest.json`: `frozen_version`, `denckring_version` (from the installed package
  metadata), the template versions the bench records in a manifest for these suites, and per
  file `{lines, sha256}`. Pretty-printed with `indent=2`, sorted keys, trailing newline.
- CLI `denckring-bench freeze --out DIR`: refuses if `DIR` exists; writes all ten files and
  the manifest.
- Tests:
  - rebuilding the set in `tmp_path` gives byte-identical files to the committed `frozen/v1/`
    (path resolved from the test file, so it works on a fresh checkout and in CI);
  - for each label, for seed 1, the frozen prompts equal the first prompts a fake run sends
    (use an existing fake from `fakes.py` and the `run.run` entry point; compare with the
    prompt the run records);
  - `unit_key` equals `pooling.instance_key(instance)` for every line;
  - the manifest's sha256 and line counts match the files.
- Run the command to write `frozen/v1/` and commit the files.

## Task 3: `score` (R204)

**Files:** create `src/denckring_bench/answers.py` (the answers model), extend `cli.py`
(`score` command), possibly `models.py` (`Backend` name), `protocol.py` (departure), tests
`tests/test_score.py`; README: a short "Scoring answers from your own harness" section.

- Answers file: JSONL, each line `{"unit_key": str, "answer": str}`. Refuse (exit 2, clear
  message) on a malformed line, a duplicate `unit_key`, or a key not in the frozen file.
- An `AnswersModel` implementing the `Model` protocol: given the prompt `run` sends, it returns
  the answer for the unit whose frozen prompt that is (a map prompt -> unit_key from the frozen
  file; identical prompts share an instance and a key). A unit with no answer raises
  `ModelCallError("no answer for unit <key>")`, which `run` records as that instance's error.
  It has no thinking, no usage, and refuses any repair turn (score is single-turn).
- `score FROZEN ANSWERS --model-id NAME --out-dir DIR`: refuses if `DIR` exists. For each seed
  in the frozen file: re-mint the label's plan with the frozen table's arguments, refuse
  (exit 2) if its unit keys in order differ from the frozen file's lines for that seed, then call
  `run.run` with the answers model and write `DIR/<label>-seed<N>.json`.
- Manifest: backend name `answers`; record the answers file's SHA-256 and the frozen version
  (add fields the way other optional manifest fields are added, keeping old results loadable
  and the fingerprint of every existing manifest unchanged: an absent field must stay absent).
- Protocol: `protocol.departures` reports an `answers` result as off-protocol (the bench did
  not make the calls), so `report --criterion` and the headline never count it.
- Tests: a frozen fixture built from `frozen.build` for one small label (e.g. vigilance, seed
  1) and a golden/witness answers file: all pass; a missing answer becomes an error record;
  key mismatch refused; duplicate key refused; output loads with `RunResult.load` and
  `report` reads it; `protocol.departures` is non-empty for it.

## Final: whole-branch review

Review the branch against D19 R202-R204, then update `docs/roadmap.md` (release path: frozen
set done, next release basics) and CLAUDE.md (a short "Frozen set" paragraph: `frozen/v1/`,
`FROZEN_VERSION`, rebuild test, `score`).

## Review Focus

1. A frozen prompt that differs from what `run` sends (the frozen set's whole value).
2. Fingerprint drift for existing result files from new manifest fields.
3. `score` counted toward a headline.
