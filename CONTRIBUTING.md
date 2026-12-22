# Contributing to denckring-bench

How the bench is built and the rules a change must keep. The bench is an LLM constraints
benchmark built on the `denckring` library. The binding design authority is
`docs/specs/2026-09-07-constraints-benchmark-design.md`; read it before changing behaviour.
What comes next, the current results table and the decisions still open are in
`docs/roadmap.md`; start there.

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
default. API keys come from direnv + `pass`: copy `.envrc.example` to `.envrc` (git ignores it)
and never write a key into a file.

## Commits

Stage files by name, not `git add -A`. Commit `uv.lock`. A change that moves behaviour cites its
spec ruling (`R<N>`) in the commit message.

## Upstream dependency

`denckring[en,de,de-frequency]` is the released package from PyPI, pinned exactly in
`pyproject.toml` (spec D1).
The prompt templates are the bench's own, in `src/denckring_bench/data/prompts.en.toml` (spec
D6), not denckring's catalogue hints: editing one bumps `PROMPT_TEMPLATE_VERSION` (a test pins it
to the templates' hash), and the guards in `tests/test_templates.py` hold each template to its
checker, including that every checker parameter is stated, excused as a reading policy or an
apply-only parameter by the role denckring publishes for it (`templates.EXCUSING_ROLES`), or
listed with a reason in `src/denckring_bench/data/prompt_omissions.toml`, which lists nothing a
role already excuses. The vigilance suite (spec D11 §3) reads six of
those templates (`vigilance.ROWS`): editing one of them bumps `VIGILANCE_TEMPLATE_VERSION` along
with `PROMPT_TEMPLATE_VERSION`, as does changing the suite's draw constants
(`vigilance.constants()`), and appends to `tests/data/vigilance-snapshot.json`'s history.
If `denckring` is ever pointed at a checkout again, a live run refuses to start without
`--allow-unreleased-upstream` (ruling R26), and every run records the direct URL, `HEAD` and a
dirty flag in the manifest's `upstream_source` (`src/denckring_bench/upstream.py`). A suite's
fingerprint pins each drawn row's `checker_version`, not the package version (R183;
a compose run pins every row it can draw, R196);
`denckring-bench rescore` carries results across a pin when nothing moves (R185).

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
- German (spec D18, R188-R195): `src/denckring_bench/data/prompts.de.toml` (the 36 German pool
  rows), `lipograms.de.toml`, `lipograms-length.de.toml`, `chronograms.de.toml` and
  `letter_frequencies.de.toml`, with the German wrapper text in `prompts.py`. Each suite's
  version is its `*_TEMPLATE_VERSIONS["de"]` entry (`prompts.py`; bump that entry, never the
  English constant), and the lipogram, chronogram and vigilance constants functions take
  `lang`. Snapshots are `tests/data/*-snapshot.de.json`. `tests/test_german_claims.py` holds
  every fold claim to its checker, and `levels.LEVEL_UNPROVEN` lists the rows excluded in German
  at medium and hard. Only the five headline suites have German text: `run.TEMPLATE_SUITES`
  refuses the rest, and `--compose` is refused too (R195). A non-English label carries `-<lang>`
  (`pooling.label_of`, R194). The user's fluent review approved the German text on 2026-11-01
  and the R202 supervocalic rewording on 2026-11-25; new or edited German text needs the same
  review before any paid German run.

The frozen set (spec D19, R203-R204) is `frozen/v<FROZEN_VERSION>/`: ten `<label>.jsonl` plus
`manifest.json`, written by `denckring-bench freeze --out DIR` from `frozen.FROZEN_SUITES` and
`FROZEN_SEEDS`. `tests/test_frozen.py` rebuilds it and compares bytes: any change that moves a
headline suite's instances or prompts (template edit, version bump, draw constant, lexicon,
denckring pin) fails until `frozen.FROZEN_VERSION` is bumped and a new directory is frozen. Never
rewrite an old `frozen/vN/`. `.gitattributes` keeps `frozen/**` byte-exact.
`denckring-bench score FROZEN ANSWERS --model-id --out-dir` re-mints the plan and grades through
`run.run` with `answers.AnswersModel` (backend `answers`, `Backend.answers`); its results are
always off-protocol (`protocol.departures`) and never headline. A frozen version is scorable only
by a bench whose plan still mints it.

The published results (spec D21, R206-R213) are written by `denckring-bench export --out DIR
RUN...` (`export.py`, card text in `data/results-card.md`, canary `export.CANARY`): only runs
that pool, clean and on protocol, under the current headline sets. Its charts are
`charts.py` (hand-written SVG, R212); the README's copies in `docs/img/` are drawn by
`denckring-bench charts DATASET --out docs/img` from the published export, never edited by hand.
What became of each answer (R216) is `outcomes.py`: one outcome per answer, shares whose pass
column must equal the headline, drawn as `outcomes.svg` and printed by `denckring-bench analyse`,
which with `--external` sets published scores of other benchmarks (`external.py`, files under
`docs/report/`) beside the headlines without combining them. The technical report is
`docs/report.md`; its tables are `analyse`'s output on the published export, so refresh them when
the dataset changes.
The project names its author only by the handle `senzelden` (R213); `tests/test_hygiene.py`
holds tracked files to no local paths and no e-mail addresses. CI is `.github/workflows/ci.yml`. The dataset is
`dsenzel/denckring-bench-results` on Hugging Face (`HF_TOKEN` from `.envrc`); each upload and any
change of the repository's visibility needs the user's yes.

The headline set (spec D13, R156-R158) is `src/denckring_bench/data/headline.toml`, chosen by
`denckring-bench report --criterion` and never by hand, recording each suite's fingerprint as
`--criterion` printed it (a model's result counts only under it). A new set is a new version
(bump `headline.HEADLINE_VERSIONS["en"]` and append to `tests/test_headline.py`'s `HISTORY`); never
edit a version's suites. German has its own set, `src/denckring_bench/data/headline.de.toml`
(spec D20, R205), versions from "1", with `headline.HEADLINE_VERSIONS` (`{"en": "5", "de": "1"}`)
naming each language's current one: a new German set bumps `HEADLINE_VERSIONS["de"]` and appends to
`tests/test_headline.py`'s `HISTORY_DE`. `report` prints `headline-de v<N>`, and each pooled line is
judged under its own language's set and protocol.

The run protocol (spec D14, R159-R161) is `src/denckring_bench/data/protocol.toml`
(`protocol.PROTOCOL_VERSION`): the run defaults are its values, and `protocol.departures` reads a
run's compliance from its manifest. From headline version "3" a set names its protocol, and a
model's headline needs compliant runs; `--criterion` skips labels with off-protocol runs. A new
rule is a new protocol version; never edit a version's values. Suites a provider refuses are in
`src/denckring_bench/data/exclusions.toml` (R164): `run` refuses them without
`--allow-excluded`, and no headline set may hold one. Ollama replies are streamed (R162).

The reasoning scale (spec D15, R167-R177) is `--reasoning off|low|medium|high` (default `high`),
mapped to one provider setting per backend in `src/denckring_bench/reasoning.py`; a level a model
lacks is refused, never replaced, also when the provider takes the setting and ignores it (an
answer with thinking at `off` stops the run, R181). The OpenAI, Gemini and Mistral backends are
`openai_backend.py`, `gemini.py` and `mistral.py`, each requiring `--model` and its key from the
environment (`.envrc`, `use_pass_optional`). `api.ApiClient` is the one guarded network exit for
them (the test guard refuses it off a `MockTransport`), and a refused request stops the run
(R170). `data/prices.toml` is versioned like the other tables: add an entry with a later `since`,
never edit an old one; cost is computed at report time and never stored.

Paired comparison and repeat sampling (spec D16, R178-R180): a unit's key is
`pooling.unit_key` (the instance's canonical JSON, never the model), so `compare.py` pairs two
subjects' units by (key, occurrence) and only under one suite fingerprint; `--samples K` is
outside the fingerprint (precision, not task) and seeds pool only at one K.

Results under `denckring` 0.4.0 are not comparable with 0.3.1 results on the rows whose verdicts
moved or on prompts that changed (spec D12; `docs/usage.md`, "Versions and comparability"): say so when
reporting across the pin.
Results under 0.6.0 are comparable with 0.4.0 results where `rescore` finds no move (R185), and
headline "4" is the protocol 1 set carried over (R186). Headline "5" is the first protocol 2
set (English, six reference models, bench `bf769cb`).

## Upstream internals in use

The bench imports `Lang`, `Meta`, `get`, `all_procedures`, `describe`, `get_pack`, `GoldenCase`,
`golden_cases`, `unmet_requirements` and the error classes (`InvalidParams`, `MissingCapability`,
`UnknownLanguage`, `UnknownProcedure`) from `denckring` itself, all promised as of 0.5.0 (ADR
0060), as are `Description.reading` and `pack_provenance`'s digests; the bench has no private
upstream import. The role vocabulary (`PARAMETER_ROLES`) is promised not to lose or rename a
role, but new roles (0.6.0 has `switch` and `leniency` beside `policy` and `apply_only`) are not
excused by the template guards until a ruling says so. Re-check the README's "What is stable"
against each upstream release before bumping the pin (`grep -rn "from denckring\." src tests`).
A new release may also change a checker the templates were written for: rerun the gate, which
runs the template guards. `tests/test_omission_claims.py` holds every omission reason that says
a row "is not drawn" to the pool and the suites' row sources (ruling R147).

The bench reads each parameter's role from its published schema (`x-denckring-role` in
`describe(...).params`, `templates.param_roles`): `inferred` marks a parameter the checker reads
off the text when unset (`composition.inferred_params`), and `policy` and `apply_only`
(`templates.EXCUSING_ROLES`, ruling R143) excuse an unstated parameter from a template; every
other unstated parameter needs a reason in `prompt_omissions.toml`. Since 0.5.0 the role vocabulary
(`PARAMETER_ROLES`) is promised not to lose or rename a role, but new roles may be added: re-check
for new roles against each release. The bench no longer reads meaning into a `None` default. `LanguagePack.nouns()` (the N+7
dictionary, `transforms.py`) and `meta.languages` and `meta.requires` (`transforms.transform_rows`)
are on promised surfaces (the `LanguagePack` protocol, `Meta`). Beyond those it relies on behaviour
no API promises: `Procedure.params_model()` field defaults (ruling R28's "left at its default")
and two `Report.metrics` keys. `letters` (`letters.LETTERS_METRIC`) is every letter metric's letter count;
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
and pinned by `tests/data/positions-snapshot.json`. Its word rule is `LanguagePack.word_spans`'
(on the promised protocol, but the word rule itself is the pack's), so re-check the
template's claims against each release.

The chronogram template states what `chronogram` counts (ruling R102): the seven numerals
added, never subtracted, over `letter_spans` with `fold_diacritics` on by default (case and
accents folded), digits no letters. No API promises any of this. `tests/test_chronograms.py`
holds each claim; re-read the template against each release.

The `violation.rule` strings are each row's published vocabulary since denckring 0.4.0
(`denckring.rules(procedure_id)`, under the stability promise of ADR 0059). `src/denckring_bench/data/
failure_classes.toml` maps every rule a row can emit to a failure class (spec D5; ruling R71):
the pool's, the transform rows', and the rows of the lipogram, chronogram, vigilance, turns and
positions suites. It also maps the bench's own `below_word_floor` and `above_word_ceiling`.
Re-check it per release. Some suites also count violations by rule string:
- the lipogram suite's `mean_forbidden_hits` counts `forbidden_letter`
  (`lipograms.FORBIDDEN_LETTER`);
- the vigilance letter rows' metrics count `foreign_vowel`, `letter_outside_bank` and
  `tall_or_deep_letter` (`vigilance.LETTER_ROWS`), each held to its row's checker by
  `tests/test_vigilance.py`.

`tests/test_taxonomy.py` reads the rows' published vocabulary (`src/denckring_bench/taxonomy.py`
calls `denckring.rules`; it no longer scans checker source) and names any unmapped or stale rule.
It also checks the published vocabulary against the rules the golden cases' reports emit, so a row
that under-declares fails. Upstream's `rule_categories` is not used for the bench's classes.
