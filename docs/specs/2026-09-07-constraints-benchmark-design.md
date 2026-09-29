# A constraints benchmark for language models: design

**Status:** drafted 2026-09-07; amended 2026-09-29. Phase 1 is implemented on branch
`feature/phase1` and not released.
**Depends on:** `denckring` 0.3.1 plus the unreleased `feature/hint-audit` branch (the templated
hints of upstream ADR 0050 and the 2026-09-29 hint audit), pending its release. Until then `pyproject.toml` takes `denckring` and
`denckring-en-data` from `../denckring` through path sources marked TEMPORARY, as `CLAUDE.md`
records; they go when the release lands.

Figures below that carry no version were measured at 0.1.x. The amendments of 2026-09-29 are
measured against 0.3.1 plus that branch, where the catalogue has 158 rows and 133 of them are
implemented.

## The problem

Language models are fluent and unreliable at exact form. Asked for a lipogram, a
haiku, or a sentence whose words grow by one letter each, they produce text that
reads correctly and often is not. Measuring that reliably needs a verifier that
is not itself a language model, and there are few of them.

`denckring` is 122 procedures, each with a deterministic checker and a continuous
score, catalogued with sources and validated by 532 golden cases. It was built to
let a writer work under a constraint. The same machinery measures whether a model
can.

Existing constraint benchmarks — IFEval and its descendants — hand-write a few
dozen verifiable instructions and score them pass/fail. This can do better on
four axes at once, and each is a property `denckring` already has rather than
something this project would have to build.

## What it is not

Not a poetry benchmark. Several checkers are deliberate approximations and say so
in their own catalogue rows: `alexandrine` counts syllables and does not locate
the caesura, `limerick` checks rhyme and not metre, `iambic_pentameter` rejects
the substitutions real verse uses, `alliterative_verse` compares bare first
letters. Those are perfectly good *rules to follow* and worthless as measures of
poetic quality. This measures instruction-following under a formal rule, and the
framing has to keep saying so.

Not a replacement for `denckring eval`, which asks whether the checkers are right.
This asks whether a model can satisfy them, and takes the first question's answer
as its premise.

Not a leaderboard. Publishing numbers about named models is a separate decision
with its own costs, taken later or not at all.

## Decisions

### D1. A separate repository depending on the published package

`denckring-bench` is not a workspace member of `denckring`. It depends on
`denckring` from PyPI like any other consumer — the same reasoning as
`denckring-site` D1: building it against the published distributions proves the
release is usable by someone who is not the author.

It also keeps model clients, API keys and network calls out of a library whose
whole proposition is determinism. A `denckring[bench]` extra would put an HTTP
client in the dependency tree of a package that currently needs three things.

**Cost:** a version bump upstream does not propagate. The run manifest (D7)
records the version actually used, which turns staleness into something visible
in the output rather than something silently assumed.

**Broken on the branch, knowingly.** Phase 1 needs templated hints (D6) that are not yet on
PyPI, so it builds against a path source. A fresh clone without `../denckring` beside it cannot
install until the release, and `denckring_provenance` reports 0.3.1 for code that is not 0.3.1.
The manifest's `upstream_source` (D7) says which code it was, and a live run refuses such an
install without `--allow-unreleased-upstream`.

### D2. Instances are minted at evaluation time, not written down

**This is the load-bearing decision.** 100 of the 122 implemented rows are
parameterised: `lipogram` takes a forbidden letter, `acrostic` a target word,
`syllable_count` an arbitrary pattern, `belle_absente` a name. A benchmark task is
therefore `(procedure_id, params, lang, seed)`, and the instances are generated
from the seed rather than stored.

A memorised answer is worth nothing against a forbidden letter drawn at run time.
What a model can usefully have learned is the *procedure* — which is the thing
being measured. Contamination resistance is structural here rather than a matter
of keeping a test set secret, and a secret test set is not a property a public
repository can have anyway.

Parameters are drawn from each row's own `params_schema()`, which is already
published JSON Schema, with a hand-written sampler for the rows whose parameters
are not uniformly drawable.

**As built (0.3.1 plus the templated-hints branch).** 111 of the 133 implemented rows take a
parameter. The parameters that define an instance are exactly its hint's placeholders (D6):
those are the only ones a prompt can tell the model about, so every other parameter stays at
its default. Each placeholder is drawn by a sampler registered for that `(procedure, parameter)`
pair, never for a parameter name alone, since `forbidden` is a letter on one row and a word on
another; else from the schema where it is an `enum`, a boolean or a bounded integer; else the
row is excluded as `unmintable`. Nothing defaults silently. Words come from upstream's graded
English lexicon in the pinned `denckring-en-data`, so a draw is reproducible from the lock
file. Each row's generator is seeded from `seed:procedure:lang`, so adding a row to the pool
never moves another row's instance.

**Cost, measured:** a row that needs a `source` text or a data document cannot be minted,
because the prompt cannot carry it, and neither can a placeholder with no sampler. That
removes 39 of the 83 rows otherwise eligible for Phase 1 in English: 34 need a `source` text or
a `data` document, and 5 have a placeholder no sampler covers
(`calculator_word`, `kangaroo_word`, `llull_figure`, `multiple_constraint`, `quenina`). The
Phase 1 pool is 44 rows. Transformational rows need a source-text channel beside the prompt
before they can come back.

**Cost:** two runs are not comparable unless they share a seed. D7 makes the seed
part of the manifest for exactly this reason.

### D3. Three tiers, so the verifier's uncertainty never enters the headline

- **Tier A — exact (81 rows).** Character, word and structural constraints with no
  phonetic dependency. The verifier is beyond doubt: a lipogram either contains
  the letter or it does not. **This is the headline number.**
- **Tier B — prosodic (41 rows).** Depends on `syllables`, `stress` or `phonemes`.
  Reported separately, run only with the data extras installed, and any instance
  whose verdict rests on an estimated syllable is **excluded rather than scored**.
  `Report`'s `metrics["estimated_words"]` is what makes that decidable today.
- **Tier C — multilingual (104 rows × 3 languages).** The same constraint in
  English, German and French, which isolates how much of a model's constraint
  ability survives a change of language.

Mixing these would let a syllable estimate move a headline figure, which is the
false precision this project's own house style refuses elsewhere.

**As built.** A row is Tier B if its `requires` names `stress`, `phonemes` or any
`syllables*` capability (upstream spells the one in use `syllables.heuristic`), and Tier A
otherwise. At 0.3.1 plus the templated-hints branch that gives **90 Tier A and 43 Tier B**
of 133, against the draft's 81 and 41 of 122 at 0.1.0. Tier C is a language axis over rows,
not a third value of `tier()`.

Counted by each row's own `languages`, which upstream now defines as authored editorial scope
rather than capability: English 129 rows (86 A, 43 B), German 46 (42 A, 4 B), French 44 (38 A,
6 B), and 28 in all three. By capability, on the core German and French packs this repository
installs, 83 rows run in German and 72 in French. Neither is the 104 the Tier C line assumes,
and the prompts are the tighter limit anyway (D6).

### D4. Satisfiability comes from the golden fixtures, not the generators

A benchmark must not ask for the impossible. The obvious source of a guarantee is
the 29 generators — and it is the wrong one: they are mostly *transformational*
(source text in, transformed text out), so they cannot show that a fixed form like
`haiku` is reachable from nothing.

The guarantee comes from the golden corpus instead. `denckring`'s suite enforces
that every procedure has at least one *satisfying* case in every language it
declares, so each task ships with an existence proof. A generated instance whose
parameters differ from the fixture's inherits no such proof, which is a real limit
recorded here rather than papered over: for parameterised instances the honest
claim is that the *form* is satisfiable, not that these exact parameters are.

**The proofs are not equally strong, and the difference is recorded upstream.** A
`constructed` fixture proves the form is reachable *under this checker's reading of
it* — which is the same reading the benchmark will grade against, so the proof and
the grader share whatever misunderstanding they share. An `external` one is a
published text somebody wrote before the checker existed, and proves the form is
reachable in the world.

As of `denckring` 0.1.1, **40 of 122 rows have a passing external case**; the other
82 rest on a constructed proof. Note the qualifier: 54 rows carry external evidence,
but 14 of those are `satisfied: false` cases — a documented refusal is evidence about
the *reading* and no evidence at all that the form is reachable. Tier assignment
should prefer rows with an external existence proof, and any published per-row
result should say which kind it had.

At 0.3.1 plus the templated-hints branch (2026-09-29), **42 of 133 rows have a passing
external case**; 56 carry external evidence, 14 of them refusals only. In the Phase 1 English
pool, 20 of the 44 rows have an external proof.

**A proof counts only if this install can check it.** A golden case may name requirements of
its own, beyond its row's. Existence proofs are taken only from cases whose requirements the
installed pack meets, since a case the pack cannot check proves nothing here and its recorded
verdict need not reproduce. On this install that leaves 664 of 682 cases: all 354 English
ones, 171 of 181 German and 139 of 147 French. The row figure above is the same either way.
The run records each row's proof kind, and the aggregates split by it.

### D5. Partial credit and repair are first-class, because they are what is new

`Report.score` is continuous and monotone in violation count, with
`satisfied ≡ score == 1.0`. So a model that misses a lipogram by one word is
distinguishable from one that misses by fifty — a distinction single-bit
benchmarks cannot draw.

`Violation` carries `rule`, `offset`, `found` and `expected`. Feeding those back
and re-asking measures whether a model can *use* deterministic feedback, which is
how these systems are actually deployed and is barely measured anywhere.

Metrics: `pass@k`; `score@1` (mean continuous score); **`repair@k`** (pass rate
after k rounds of violations fed back); per-tier, per-family and per-language
breakdowns; tokens and latency; and a failure taxonomy keyed on `violation.rule`.

**As built for Phase 1.** Headline `pass@1` and `score@1` are over *scored* instances, those
whose text was extracted. Beside them go `pass@1 strict`, which counts every unscored instance
as a failure, and the extraction-failure rate: empty, ambiguous and refused answers plus
failed model calls, over all instances. Publishing both pass figures stops them being
confused, at the cost of two pass numbers per run. Aggregates split by family and by proof
kind (D4). The failure taxonomy is, for now, raw `violation.rule` counts. The mapping this
section calls for does not exist yet.

`repair@k` is built as a conversation (`--repair-rounds K`, default 0: single-turn). Only an
answer that was scored and unsatisfied is repaired. The feedback is rendered from its `Report`
alone: a lead line, the score (an unsatisfied one never printed as 1.000), one line per
violation with whichever of rule, found, expected and offset are set (values cut at 200
characters), at most 20 then "... and N more", and the first prompt's fence instruction. It is
versioned and English only. A chain ends at the first satisfied or unscored attempt, or
after K rounds. Earlier answers go back to the API exactly as it returned them, thinking blocks
included, and the history is only appended to; those blocks stay out of the result JSON.
`repair_at_k[k]`, k = 0..K, is over the instances scored at round 0, so `repair_at_k[0]` is
`pass@1` and the list never falls. A repair that ends unscored stays a failure and is counted
(`repair_unscored`). Round 0's tokens stay in `tokens_in`/`tokens_out` and the repairs' are
counted apart, so a run with repairs compares with one without. **Cost:** each round is one more
call for every instance still unsatisfied, up to `(1 + K)` times the calls of a single-turn run.

**Cost:** `rule` strings are explicitly *not* stable upstream (the README says so).
The taxonomy must therefore be built as a mapping this repository owns, and
expected to need maintenance across `denckring` releases.

### D6. Prompts come from the catalogue, not from a model

`prompt_hints` is populated for all 156 rows in all three languages, author-written.
A prompt is that hint plus the instance's rendered parameters. Nothing in the
prompt path is model-generated, so the benchmark does not measure one model's
paraphrase of a task.

**Corrected 2026-09-29: D2 and D6 conflicted as written, and the first sentence was wrong.**
Every hint had been written for the row's default parameters. `lipogram`'s said "the letter
"e"" whatever `forbidden` was, so a minted instance would have asked for one task while the
checker judged another. Upstream ADR 0050 (the templated-hints branch) resolves it: hints are
`str.format` templates over the row's parameters, rendered by `denckring.prompt_hint`, which
validates values as `check` does and refuses a `None` placeholder rather than phrasing it. A
prompt here is that rendered hint followed by a versioned wrapper that asks for the text in one
fenced block (D7 records the version), and an instance's defining parameters are exactly the
hint's placeholders (D2).

Hints are not in all three languages. On that branch, English has one for all 158 catalogue
rows, German for 5 and French for 1, and 76 of the 133 implemented rows have a hint in every
language they declare. The wrapper exists in English only, so Phase 1 runs in English only,
and Tier C waits on hints that have to be written upstream, not translated here by a model.

**`deterministic: false` is about generation.** 14 rows carry it. Measured on 2026-09-29 on
this branch, their checkers returned identical `Report`s, provenance aside, for every golden
case the installed packs can check, both when checked twice in one process and across separate
processes under different hash seeds. That is 50 of their 62 cases, on 12 of the rows; the
other two rows need `pos`, which is not installed. The flag describes `apply`, not `check`, so
it is not a pool criterion. A test keeps check-twice equality for every pool row.

### D7. Every run emits a manifest that reproduces it

`denckring` stamps `provenance` on every `Report` and `Production`, and has since
0.1.1: package version, an independently-moving schema version, the pack that
answered and the versions of the data distributions it read, the `fold_diacritics`
policy, and the seed. Verified against a clean install from PyPI:

```json
{"denckring": "0.1.1", "schema_version": "1.0",
 "pack": {"lang": "en", "pack": "EnglishDataPack",
          "data": {"denckring-en-data": "0.1.1"}},
 "fold_diacritics": true, "seed": null}
```

The data versions are a map rather than one string because German is three
distributions layered by one pack, and a single version there would be a lie about
two of them. `schema_version` moves independently of the release, so a caller
parsing these objects can tell a shape change from a patch.

A run manifest carries that plus the model id, sampling parameters, the instance
seed, the prompt template version — **and the wall-clock time the run started**.

**As built.** The manifest has `bench_version`; `denckring_provenance`; `model_id`; `sampling`
(`max_tokens` and `effort`); the run `seed`, `n`, `lang` and `origin` (`minted` or `fixture`;
a fixture run records `n` as `null`, and its instances do not depend on the seed);
`prompt_template_version`; `repair_rounds` and `feedback_template_version` (`null` when
`repair_rounds` is 0); `word_source` (distribution, version and filter of the lexicon words
are drawn from, `null` for a fixture run); `limit`; `started_at` (UTC, ISO 8601); and
`python_version`. Each instance's own seed comes from the run seed, and each per-instance record
keeps its parameters, prompt, completion, extraction and full `Report`, and under `repairs` the
same for each repair attempt, feedback prompt included; it is journalled once its chain ends.
`denckring_provenance` is `Report.provenance` without `fold_diacritics`. That field is the
policy one check applied, a check parameter that is `null` where a procedure compares no letters,
so it differs between rows of one healthy run. It stays on each record's `Report`. Two scored
records whose remaining provenance differs make the run fail rather than publish a mixed number.
So that such a failure, a checker bug or a Ctrl-C does not discard completions already paid for,
`run` appends the manifest as known before the first model call and then each record, as it
lands, to `<out>.jsonl`; the CLI removes that journal once `<out>` is written. A record is
journalled when its repair chain ends, so a crash mid-chain loses that one instance's attempts.

`upstream_source` is `null` for a released install. When `denckring` is installed from a path,
an editable checkout, a VCS URL or an archive (it has a PEP 610 `direct_url.json`), it records
that direct URL and, for a local git checkout, `git rev-parse HEAD` and whether
`git status --porcelain` was non-empty. A number measured on unreleased code then says which
code. Because it spends money on that code, a live run refuses such an install unless given
`--allow-unreleased-upstream`; a `--fake` run needs no flag and records the field all the same.

There is no temperature, since the default model rejects non-default sampling, so `effort` is
the recorded knob. The CLI sends it explicitly (`high` unless `--effort` says otherwise), since
the API's own default depends on the model. There is no refusal fallback either. A refusal is recorded as a refusal with
its category, never rescued by a second model, because a fallback silently changes the model
being measured. The cost is lower coverage, which the extraction-failure rate (D5) shows.

**The timestamp belongs here and deliberately not on the `Report`.** A verdict is
reproducible from versions and a seed; a clock adds nothing you can re-run from, and
stamping one would make the same input produce a different object every time, which
costs equality, caching and the round-trip tests. A benchmark *run*, unlike a
verdict, genuinely is an event — it happened once, against model weights that may be
withdrawn or silently revised — so the time is part of what makes it citable.

A published number that cannot be reproduced from its own metadata is an anecdote.

## Risks, stated rather than discovered later

**The benchmark inherits every checker's interpretation.** A checker that reads a
constraint wrongly produces a wrong score wearing a deterministic justification,
which is worse than an obviously fuzzy metric because nobody argues with it.

The mitigation is upstream and is measurable: as of `denckring` 0.1.1
(2026-09-09), **66 of 560 golden cases (11.8%) name a source outside the `denckring`
repository**, up from 38 of 532 (7.1%) at 0.1.0; 491 were written for its suite and 3
were produced by the implementation they test. At 0.3.1 plus the templated-hints branch
(2026-09-29) it is **85 of 682 (12.5%)**, with 593 constructed and 4 self-generated.
`denckring eval` reports that split on its own third line. Raising it is the single most
valuable thing that can be done for this benchmark's credibility, and it happens in the other
repository.

**That it works is no longer a hope.** The texts added between 0.1.0 and 0.1.1 found
four defects the 491 author-written cases could not, three of them in exactly the
shape this risk names — a checker reading a constraint more narrowly than its own
catalogue entry promised. Refrains were compared byte-for-byte, so a villanelle
returning `Tourterelle:` and then `Tourterelle.` was read as broken; `anaphora` and
`epistrophe` were defined over "successive clauses or lines" and implemented over
lines only, so the most quoted epistrophe in English was invisible to the row named
for its figure. Had the benchmark shipped on 0.1.0, it would have scored models
against all three, deterministically and wrongly.

**French is capped at 104 of 122 rows, permanently.** The 18 gaps are accentual
metres blocked on `stress`, which French does not have lexically. Tier C must
report that as a property of the language, never as a gap in the model.

**Refusals and formatting are confounds.** A model that answers with commentary
around its text fails a checker for a reason that is not constraint ability. The
harness needs an extraction step, and its failure rate must be reported separately
rather than folded into the score.

As built, extraction is strict and never edits the text inside a fence beyond turning CRLF
into LF. Exactly one fenced block (backticks at column 0, closed by the same number of
backticks) gives `fenced`; commentary around one closed block is allowed. A response with no
well-formed fence gives `bare` and is checked as written, less leading and trailing blank
lines, with no heuristic stripping of commentary. An unclosed fence or a second block gives
`ambiguous`, a blank block or blank answer `empty`, and a refusal stop reason `refused`. Only
`fenced` and `bare` are scored. A model that ignores the fence instruction therefore loses
under `bare` in plain view, instead of being quietly repaired by a heuristic that could also
eat a poem's indented lines.

## Phase 1

Tier A only, one model, `pass@1` and `score@1`, no repair loop, results to JSON.
Enough to prove the loop end to end: mint an instance, render a prompt, call a
model, extract the text, check it, aggregate. Everything in D5 beyond `score@1`,
and tiers B and C, come after that works.

**Built, 2026-09-29, on `feature/phase1`.** Measured against 0.3.1 plus the templated-hints
branch, English only:

- The pool is 133 rows less 43 Tier B, 4 not offered in English and 3 whose pack lacks
  `pos`. That leaves 83 eligible, and less the 39 unmintable (D2) it is **44 rows**. A row
  also needs an English hint and a satisfied golden case the pack can check, and no row fails
  on those today. `denckring-bench pool` prints the rows and every exclusion by reason.
- `denckring-bench run --fake --fixture-params --seed 1` runs the whole loop offline, for
  free. It uses each row's renderable golden cases as instances (32 instances over 32 rows,
  since 12 rows have no fixture whose hint placeholders are all set and whose other
  parameters are at their defaults: a case like `pangram` with `perfect` would grade a
  stricter task than its prompt states) and a fake model that
  answers with their golden texts, so every stage is exercised against a known outcome of
  `pass@1` 1.0.
- A live run is `denckring-bench run --seed N` without `--fake` (plus
  `--allow-unreleased-upstream` until the hints are released, D1). It calls the Anthropic API
  once per instance (44 at the default `n=1`), plus up to `K` more per failed instance with
  `--repair-rounds K` (D5), and **spends money**.
- **First live runs, 2026-09-29.** A 5-instance smoke run and one full run, both
  `claude-sonnet-5-5` at effort high, seed 1, `n=1`, no repair rounds. The full run
  (`runs/full-seed1-n1.json`, git-ignored; upstream `feature/hint-audit` at `8af1e3a`, after
  the hint audit in `docs/audits/2026-09-29-hint-audit.md`) scored 42 of 44 instances: `pass@1`
  0.857, `pass@1 strict` 0.818, `score@1` 0.993, extraction-failure rate 0.045 (two answers
  that corrected themselves in a second fenced block). One seed and one sample per row: this
  shows the loop runs live, not how the model ranks.
