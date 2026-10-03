# Plan: vigilance suites and upstream adoption (2026-10-03)

Why: D10 showed Sonnet 5.5's weakness is per-word letter vigilance (lipograms 0.15). Research
round 2 ranked six ways to press on it; the denckring audit listed 38 upstream changes. User
decisions, 2026-10-03: implement everything; upstream as stacked 0.3.2 and 0.4.0 branches with
pushed PRs (no merge, tag or release); the bench adopts them on its own branch against the
checkout, merged only after a release re-pins PyPI; the headroom suites go to main now. Design:
spec D11 (binding), and the audit (copied to `docs/audits/2026-10-03-upstream-learnings.md`).
Paid probes wait for the user (the API key cannot be decrypted remotely).

## Global constraints
- Gate: `uv run pytest -q`, `uv run mypy --strict src tests`, `uv run ruff check .`,
  `uv run ruff format --check .`. Tests never touch the network; `--fake` only.
- Defaults stay byte-identical: the reproduction test and the transform, composite and lipogram
  snapshots pass unchanged; new manifest and aggregate keys are omitted from other suites' JSON.
- Follow the lipogram suite (D10, `lipograms.py`) and the transform suite (D9) as the pattern for
  a suite: `Suite` literal, template file and version, versioned snapshot, manifest validators,
  CLI summary, D6 template guards, taxonomy coverage of the suite's rows.
- Tests assert rules, not today's counts; red-proof every new guard once.
- Spec D11 is binding; where implementation shows it wrong, stop and report. Amend the spec
  tersely with what is built; number rulings from R84 (read the spec's last ruling first).
- One trailer `Assisted-by: Claude:claude-opus-5-5`; stage by name; never push; nothing under
  `.superpowers/` committed. Bash sandbox fails here: `dangerouslyDisableSandbox: true`.

## Task V1: public imports and the shared letter metrics
- Import `Lang`, `Meta`, `get`, `all_procedures` from `denckring` (public since 0.3.1) instead of
  `denckring.core.*`, and `describe(pid).reading.determinacy` where the tier rule allows; update
  CLAUDE.md's "Upstream internals" list to what remains internal.
- `data/letter_frequencies.toml` (English letter frequencies with a cited source) and the shared
  metrics of D11: hits per 100 words with a Poisson interval, the avoidance ratio, for the
  lipogram suite now (and any suite whose failures are forbidden letters later). Omitted for
  other suites.

## Task V2: the length ladder (D11 §1)
- `--ladder size|length` on the lipogram suite; the length rungs, the window and
  `above_word_ceiling` (taxonomy class `length`), `by_length`, λ and W50. Template states the
  window. Version bump and snapshot history only for the new ladder's content; the size ladder's
  prompts and snapshot entries stay byte-identical.

## Task V3: chronograms at length (D11 §2)
- `--suite chronogram`; draw, DP witness, template, floor, aggregates (distance from Y).

## Task V4: the vigilance suite (D11 §3)
- `--suite vigilance`; row selection and per-row draws (univocalic vowels a/e/i/o, letter banks of
  8–10 common letters ≥ 100 words), the 150-word floor (not for `serial_lipogram`), `by_row`.

## Task V5: feedback modes (D11 §4)
- `--feedback located|count|blind` for every suite's repair; `count` and `blind` texts versioned
  (feedback template version bump only if `located` text changes; it must not); repair@k by mode.

## Task V6: accumulating turns (D11 §5)
- `--suite turns`: the conversation driver (reuse the repair replay), per-turn grading with the
  cumulative set, the single-turn controls, aggregates.

## Task V7: word positions (D11 §6)
- `--suite positions`: telestich and acrostic by word, target draws from letters with ≥ 9
  word-final/initial lexicon words, witness, aggregates by kind and length.

## Task V8: upstream adoption (bench branch `upstream-0.4`, after the upstream branches exist)
- Point `denckring` at the upstream checkout (0.4.0 branch) with the R26 guard; delete the
  workarounds the audit lists (R74 line stripping, `inferred_params`, the AST scanner's discovery
  in favour of published rules, private imports, most of `prompt_omissions.toml`); regenerate the
  composition exclusions and taxonomy; bump every version whose content moves; gate green.
  Not merged to main until the user releases and re-pins.

## Task V9: validation (controller)
- Local runs of each new suite on gemma4 (free). Paid probes are listed for the user, with call
  counts, and run only on the user's go-ahead.
