# Plan: hint audit + repair@k (overnight, 2026-09-29)

Spec: `docs/specs/2026-09-07-constraints-benchmark-design.md` (D5 repair@k, D6 prompts).
User approvals for this plan: local commits only, no push, no PR changes (PR #34 untouched);
one live run, `n=1` over the full pool, after the hint fixes. Nothing else may spend money.

## Global constraints
- Bench gate: `uv run pytest -q`, `uv run mypy --strict src tests`, `uv run ruff check .`,
  `uv run ruff format --check .`. Upstream gate: its four commands plus `uv run denckring eval --all`.
- Commits end with the single trailer `Assisted-by: Claude:<model-id>`; stage files by name;
  never push. Tests never touch the network (bench `tests/conftest.py` guards this).
- Bash sandbox fails in this environment: use `dangerouslyDisableSandbox: true`.

## Task H — Hint audit and fixes (upstream `../denckring`)
Branch `feature/hint-audit` from `feature/templated-prompt-hints` (479c995). For each of the
44 rows `uv run denckring-bench pool` lists as eligible (run from the bench), read the English
hint, the catalogue definition and the checker, and judge: would a competent writer who follows
the hint literally produce text this checker accepts? Defects to look for: the output form is
unstated (the eodermdrome hint "Find words whose..." got an annotated list, and the whole list
was graded); a unit the checker defines that the hint does not (epistrophe splits clauses at
commas, so "…mill, moving," ends a clause at "mill"); an unstated threshold or scope. The
smoke-run evidence is in the bench's `runs/smoke-seed1-limit5.json`.
- Fix a defective English hint by rewording it (placeholders unchanged unless a
  placeholder is itself the defect). Do not change checker behaviour or golden fixtures. Where
  de/fr hints share a defect, fix them only if the fix is mechanical, otherwise list them.
- One commit per coherent group, each commit message giving the defect and the evidence.
- Deliverable: `docs/audits/2026-09-29-hint-audit.md` in the BENCH repo (a table: row,
  verdict ok / fixed / flagged, one-line reason; plus the de/fr items left for the user),
  committed on the bench branch `feature/hint-audit-record` from `main`.

## Task R — repair@k (bench `feature/repair-loop` from `main`)
Spec D5: "feeding [violations] back and re-asking measures whether a model can use
deterministic feedback"; `repair@k` = pass rate after k rounds of violations fed back.
Rulings (the controller's, binding):
- R30: `--repair-rounds K` (default 0 = today's behaviour, byte-identical records except new
  empty fields). Only an instance whose round-0 answer was scored and unsatisfied is repaired.
  A chain ends when an attempt is satisfied, unscored (extraction failure or model error,
  recorded), or K rounds are spent.
- R31: the feedback message is rendered from the `Report` alone, versioned
  (`FEEDBACK_TEMPLATE_VERSION` in the manifest), English only (other langs raise like
  `prompts.py`): a lead line, the score, one line per violation giving rule, found, expected
  and offset (only the fields that are set), capped at 20 with "... and N more", then the same
  fence instruction the first prompt used (reuse, do not copy, the wrapper text).
- R32: multi-turn goes through the `Model` protocol as a conversation. The Anthropic client
  must replay each earlier assistant turn's content blocks exactly as the API returned them
  (thinking blocks included, unmodified); check this against the claude-api skill's
  Python docs (`/tmp/claude-1000/bundled-skills/2.1.284/604c5e23d51e8dae4807acc5a93c970c/claude-api/python/`)
  rather than from memory. The raw blocks stay out of the published JSON unless needed for
  replay within the run.
- R33: `repair_at_k: list[float]` in `Aggregates`, index k = 0..K, over instances scored at
  round 0, so `repair_at_k[0] == pass_at_1` by construction (test it) and the list never
  decreases (test it). Also count the repair attempts that ended unscored.
- R34: each `InstanceRecord` gains `repairs: list[...]` (feedback prompt, completion, error,
  extraction, report per attempt), default empty; the journal writes the record after its
  chain completes. The CLI summary prints repair@k when K > 0.
- `golden_fake` stays single-turn-correct; the tests script a FakeModel that fails once and
  succeeds on feedback, one that never improves, and one whose repair raises or loses its fence.

## Task L — the live run (controller)
After H lands and its gate passes, with `../denckring` committed and clean:
`direnv exec . uv run denckring-bench run --seed 1 --allow-unreleased-upstream --out
runs/full-seed1-n1.json` (no repair rounds: the approved budget is ~44 calls). Report raw.
