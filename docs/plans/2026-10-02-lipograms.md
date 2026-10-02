# Plan: the lipogram suite (2026-10-02)

Why: composition, prosody and transforms gave no headroom above Sonnet 5.5; a 30-call probe
found multi-letter lipograms do (2 of 9). User decisions, 2026-10-02: a separate suite
(`--suite lipograms`), letters drawn from frequent letters with a vocabulary floor, and one paid
Sonnet validation of about 40 calls once built and gated. Design: spec D10
(`docs/specs/2026-09-07-constraints-benchmark-design.md`), the binding authority.

## Global constraints
- Gate: `uv run pytest -q`, `uv run mypy --strict src tests`, `uv run ruff check .`,
  `uv run ruff format --check .`. Tests never touch the network. Never run `denckring-bench`
  against a model; `--fake` only. Live runs are the controller's.
- `--suite constraints` and `--suite transforms` leave every prompt, instance and record
  byte-identical: the committed reproduction test and both snapshots pass unchanged.
- Follow the transform suite (D9, `transforms.py`) as the pattern for a suite: its `Suite`
  literal, `CHANNELS`, template file, versioned snapshot (`tests/versioned_snapshot.py`),
  manifest fields and CLI summary.
- Tests assert rules, not today's counts; red-proof every new guard once.
- Spec D10 is binding; where implementation finds it wrong, stop and report rather than build
  something else. Amend the spec tersely for what is built.
- One trailer `Assisted-by: Claude:<model-id>`; stage by name; never push; nothing under
  `.superpowers/` committed. Bash sandbox fails here: `dangerouslyDisableSandbox: true`.

## Task L1: lipogram minting, template and proof (no pipeline changes)
- `lipograms.py`: `SIZES = (1, 2, 3, 4)`, `LETTERS = "etaoinshr"`, `MIN_WORDS_LEFT = 250`,
  `LIPOGRAM_WORDS = 150`, `MAX_ATTEMPTS = 100`; `words_left(letters, lang)` over the bench's
  everyday lexicon (the one `mint` draws from: `graded_words`, band ≤ `WORD_BAND`, ASCII lower);
  `mint_lipogram(size, lang, seed) -> Instance` (`procedure_id` `consonantal_lipogram`,
  `params={"forbidden": <letters in draw order>}`, `suite="lipograms"`, its own rng key so it
  never shares a stream with other suites); `witness(instance) -> str` (D10's construction);
  `drawing_constants()`.
- Every minted instance: its witness passes the checker and has ≥ `LIPOGRAM_WORDS` words, at
  60 seeds per size (test). The draw meets the floor, is deterministic per seed, never repeats a
  letter, and is redrawn rather than failed below the floor; exhausting the attempts raises.
  Red-proof the floor test by lowering the check.
- `data/lipograms.en.toml` with D10's template; rendering names each letter quoted and
  comma-separated (test: every forbidden letter appears quoted in the prompt, the raw string
  never does unless it is one letter). D6's guards in `tests/test_templates.py` cover it
  (placeholders name parameters; every checker parameter stated or listed in
  `prompt_omissions.toml` under a `[lipograms...]` table). `{words}` is the suite's stated floor,
  not a checker parameter: handle it as the transform suite handles its channel, or rule on a
  cleaner way and record the ruling.
- `LIPOGRAM_TEMPLATE_VERSION = "1"` in `prompts.py` and a committed snapshot
  `tests/data/lipogram-snapshot.json` (each size, two seeds: params and prompt) with an
  append-only digest history, as the transform snapshot.
- Extend `Suite`/`SUITES` and `Instance.suite` to `"lipograms"` without changing any byte of the
  other suites' instances or prompts.

## Task L2: the suite through the pipeline
- `plan_instances`/`run` for `suite="lipograms"`: `n` instances per size from the instance
  seeds; graded by the checker plus the 150-word floor (the levels machinery: `LengthVerdict`,
  `below_word_floor`, score × `min(1, words/floor)`); shape `open`, level proof `construction`.
  Refuse `--level` other than easy, `--compose` other than 1 and `--fixture-params`.
- Repair: the constraints feedback (D10).
- Manifest: `suite="lipograms"`, `lipogram_template_version`, and the drawing constants;
  validators like the transform ones. Aggregates: `by_size` (instances, pass@1, score@1 per size)
  and `mean_forbidden_hits` over failed scored answers (count of `forbidden_letter` violations);
  omitted from the JSON of other suites.
- Fakes: the witness fake passes every instance (pass@1 1.0); a scripted fake adding one
  forbidden letter fails it with one hit.
- CLI `--suite lipograms` and a summary: pass@1 by size, mean hits, extraction failure rate.
- Spec: amend D10 with what is built (rulings), D7 manifest fields, D5 aggregates.

## Task L3: validation (controller, after the final review)
- Local first: gemma4 n=10 (40 calls), free.
- Paid, approved 2026-10-02: Sonnet 5.5, effort high, seed 1, n=10 (40 calls). Record both in
  the spec's Validation section and in memory.
