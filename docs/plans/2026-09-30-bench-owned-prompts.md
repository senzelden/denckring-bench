# Plan: the bench owns its prompt templates (2026-09-30)

User decision, 2026-09-30: the benchmark owns its prompt templates instead of rendering
denckring's catalogue hints, and depends on the released `denckring[en]==0.3.1` from PyPI. This
reverses the upstream-template route (spec D6 "Corrected 2026-09-29", D1's temporary path
source, ruling R26's reason for existing). The upstream work stays upstream as an improvement to
denckring itself (PR senzelden/denckring#34), and the bench no longer waits on it.

## Global constraints
- Gate: `uv run pytest -q`, `uv run mypy --strict src tests`, `uv run ruff check .`,
  `uv run ruff format --check .`. Tests never touch the network; never run `denckring-bench`
  without `--fake` (a live run spends money and is not part of this task).
- One trailer `Assisted-by: Claude:<model-id>`; stage by name; never push. Bash sandbox fails in
  this environment: use `dangerouslyDisableSandbox: true`.

## Task P — prompt templates in the bench
1. **Templates.** A data file in the package (`src/denckring_bench/data/prompts.en.toml` or
   similar; stdlib-readable, no new dependency) holding, per procedure id, the English hint
   template **byte-identical** to denckring's catalogue at upstream `10f4afb`
   (`../denckring`, branch `feature/hint-audit`), for every implemented row that has an English
   hint there, so pool eligibility and every exclusion reason stay as they are today. A header
   comment gives the provenance (upstream repo, commit, date) and says the bench now owns the
   text. Copy it programmatically from `../denckring` before switching the dependency, and
   commit the script's output, not the script, unless keeping the script is clearly useful.
2. **Renderer.** `prompts.py` renders from those templates, replacing `denckring.prompt_hint`,
   with the same semantics: parameters the instance does not set take the row's defaults;
   values are validated as `check` validates them (use the row's public params model / schema);
   lists render joined with ", "; a placeholder whose value is `None` raises (bench-local
   errors replacing `NoPromptHint`/`UnsetHintParameter`); the composite `multiple_constraint`
   behaviour (ruling R19) is kept only if that row is in the pool. `mint.py` and `tiers.py` read
   placeholders and hint presence from the bench templates (a `string.Formatter` parse replaces
   `denckring.core.hints.placeholders`).
3. **Equivalence, proved before the switch.** While `../denckring` at `10f4afb` is still
   installed: for every row of `mintable_pool("en")` at several seeds and every fixture
   instance, the bench renderer equals `denckring.prompt_hint` exactly. Record the result in
   the report. Then commit a test fixture of the 44 `(instance, prompt)` pairs from
   `runs/full-seed1-n1.json` (the first full live run; `runs/` is git-ignored, so copy only
   those fields into `tests/data/`) and a test that the renderer reproduces every one of those
   prompts exactly — the prompts that run measured stay reproducible.
4. **Guards move here.** Port the two upstream guards that protect benchmark validity to run
   against the bench templates and denckring's checkers: no example offered in a template
   (quoted literal not a placeholder; after such as / as in / e.g. / for example / for
   instance / like; "as X spells/becomes/reads/turns into Y") passes its checker alone; every
   template of a row with a `clause` unit says where a clause ends. Plus: every placeholder
   names a real parameter of its row. Red-proof each by breaking one template.
5. **Switch the dependency.** `denckring[en]==0.3.1` from PyPI; delete both `[tool.uv.sources]`
   entries and the TEMPORARY comments; `uv lock`; commit `uv.lock`. Every
   `from denckring...` import must resolve against the PyPI release (re-check the list in
   CLAUDE.md "Upstream internals in use"). Remove whatever only existed for the path source:
   keep `upstream_source` in the manifest (it is `null` for a released install and still guards
   a future path install) and keep `--allow-unreleased-upstream`, unless either is now dead
   code by its own logic — then say so rather than deleting silently.
6. **Docs.** Amend spec D1 (the dependency is now the release), D6 (the bench owns its prompt
   templates, copied from the audited catalogue at `10f4afb`; why: the benchmark should not
   wait on denckring releases to change a task statement; cost: templates can drift from
   checker semantics, held by the guards in item 4; denckring's own hints remain its
   business), D7 (`PROMPT_TEMPLATE_VERSION` now covers the template file: pin the version to a
   hash of the file in a test, so any template edit forces a bump; the text is unchanged, so it
   stays "1"). README install (no sibling checkout), CLAUDE.md (no TEMPORARY section; the
   internals list re-checked). Spec's "First live runs" bullet stays true.
7. **Verification.** Fresh-clone check: `git clone` the repo to `$TMPDIR`, `uv sync`, run the
   gate and `denckring-bench run --fake --fixture-params --seed 1` there, with no
   `../denckring` beside it. Report both outputs.
