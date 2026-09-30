# Plan: difficulty levels, repair of unscored answers, failure taxonomy (2026-09-30)

Why: the first live runs sit near the ceiling (pass@1 0.86–0.88, score@1 0.993, repair@2
1.000). Most pool rows let the model choose the length (median answer 15 words) and parameters
are drawn uniformly, so the benchmark barely separates anything. User decisions, 2026-09-30:
graded levels from a bench-owned length floor plus harder draws; a too-short answer fails, with
length reported separately; the repair loop also gives format feedback to unscored answers;
one paid validation run afterwards, `n=3` at easy and at hard, no repair.

## Global constraints
- Gate: `uv run pytest -q`, `uv run mypy --strict src tests`, `uv run ruff check .`,
  `uv run ruff format --check .`. Tests never touch the network. Never run `denckring-bench`
  without `--fake`: live runs are the controller's, after the final review.
- Tests assert rules, not today's values; red-proof each new guard once.
- One trailer `Assisted-by: Claude:<model-id>`; stage by name; never push. Bash sandbox fails
  here: use `dangerouslyDisableSandbox: true`.
- The spec (`docs/specs/2026-09-07-constraints-benchmark-design.md`) is the design record:
  amend D2/D5/D7 tersely in its style for whatever each task changes.

## Task A — repair unscored answers; housekeeping
- R41: an answer whose extraction is `empty` or `ambiguous` (at round 0 or in a repair round)
  gets a repair round with a fixed, versioned format message (part of the feedback templates,
  so `FEEDBACK_TEMPLATE_VERSION` bumps) saying what was wrong (no fenced block / more than one)
  and repeating the fence instruction. `refused` and model errors still end the chain.
- R42: keep `repair_at_k` exactly as defined (over instances scored at round 0,
  `repair_at_k[0] == pass_at_1`) and add `repair_at_k_strict` over all instances
  (`[0] == pass_at_1_strict`, non-decreasing). Both invariants tested.
- Manifest records the bench's own git commit and a dirty flag (`bench_source`; `null` when
  not run from a git checkout), next to `upstream_source`.
- Count repair attempts that hit `max_tokens` (`repair_truncated`).

## Task B — failure taxonomy (spec D5)
- A repo-owned mapping (data file) from every `violation.rule` string a pool row's checker can
  emit, plus the bench's own rules (Task C's `below_word_floor`), to a small set of failure classes
  (choose them from what the rules are; e.g. letter use, word choice / lexicon, form and
  count, order and position, length). Each class has a one-line definition.
- Guard: enumerate the rule strings the installed `denckring` can emit for pool rows
  (static scan of its procedure sources for rule literals, cross-checked against the rules
  seen in golden-case reports), fail on any unmapped rule and on any stale mapping entry.
  Red-proof both directions.
- Aggregates gain `failure_classes` (counts over failed scored reports), beside the raw
  `violation_rules`.

## Task C — difficulty levels
- `--level easy|medium|hard` (default `easy`). **Easy is today's behaviour, byte for byte**:
  same instances for the same seed, same prompts; the committed live-run reproduction test
  must still pass unchanged for easy. The level is part of each minted instance and of the
  manifest; the per-row draw rng for medium/hard includes the level so levels draw
  independently, while easy's rng string stays as it is.
- A bench data file classifies every pool row: `open` (the model chooses the length: free
  prose or verse with no count its parameters fix) or `shaped` (length fixed by form or
  parameters: sestina, word squares, acrostics with a target, …), with a one-line reason per
  row. Test: every pool row is classified, no stale entries.
- Length floor for `open` rows: none at easy, 100 words at medium, 300 at hard. It is stated
  in the prompt by the wrapper (not the templates), e.g. "Write at least 300 words.", so the
  templates stay bench-owned catalogue text. Word counting is deterministic and documented;
  use the language pack's word segmentation if public, else a documented regex. The wrapper
  text changes, so `PROMPT_TEMPLATE_VERSION` bumps to "2"; the reproduction test keeps
  asserting that easy prompts equal the recorded ones.
- Grading: an instance is satisfied only if the checker is satisfied AND the floor is met.
  The record keeps the checker's `Report` untouched and adds a bench length verdict
  (`words`, `floor`, `met`); a missed floor adds the bench violation `below_word_floor` (in repair
  feedback too; R46: not `too_short`, which eodermdrome already emits for a text under two
  letters). score = checker score × min(1, words/floor). Aggregates add
  `length_met_rate` and pass/score by whether the floor was met, so checker failures and
  length failures stay apart.
- Harder draws per level, per row, in the same `(procedure_id, param)` registry style:
  letters weighted toward frequent letters at hard (forbidding e/t/a/o is hard; the pack's
  letter frequencies, or a documented table), longer target words, higher minimums and
  tighter windows within schema bounds. Every medium/hard setting must stay satisfiable:
  give each row's hard setting a one-line satisfiability note (a known text, a construction,
  or a golden fixture at that setting) in the data file, and mark rows where none exists
  `unproven`; aggregates report pass by that flag like `by_proof` (spec D4).
- Fake runs: `golden_fake` cannot satisfy floors; add a fake that pads or a scripted model so
  a medium/hard fake run exercises both a met and a missed floor.

## Task L — validation run (controller, after the final review)
`n=3`, seed 1, effort high, no repair: one run at `--level easy`, one at `--level hard`.
Report raw, with pass by level, by open/shaped, by length met, and failure classes.
