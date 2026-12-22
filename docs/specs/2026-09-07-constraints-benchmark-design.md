# A constraints benchmark for language models: design

**Status:** drafted 2026-09-07; amended 2026-09-29, 2026-09-30 and 2026-10-05. Phase 1 is implemented on
branch `feature/phase1` and not released.
**Depends on:** the released `denckring[en]==0.4.0` from PyPI (D1; 0.3.1 until 2026-10-05, see D12,
which also says why results under the two are not comparable on some rows). Since 2026-09-30 the prompt
templates are the bench's own (D6), copied from the audited hints of upstream's
`feature/hint-audit` branch at `10f4afb`, so the bench no longer waits on that branch's release.

Figures below that carry no version were measured at 0.1.x. The amendments of 2026-09-29 were
measured against 0.3.1 plus that branch, where the catalogue has 158 rows and 133 of them are
implemented; 127 of those are implemented in 0.3.1 itself, and the six the branch adds
(`antonymic_substitution`, `antonymic_translation`, `definitional_translation`,
`homophonic_translation`, `perverb`, `synonymic_substitution`) were all unmintable, so the Phase
1 pool is the same 44 rows on either.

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

**Restored 2026-09-30.** Phase 1 first built against a path source to `../denckring`, because
it rendered upstream's templated hints (D6), which are not on PyPI. The bench now owns its
templates, so it depends on the released `denckring[en]==0.3.1` again and a fresh clone
installs with nothing beside it. The first live runs were made on the path source, and their
manifests' `upstream_source` (D7) says which code; the pool rows' checkers are the same in 0.3.1
(only docstrings and new rows differ between `v0.3.1` and `10f4afb` under
`src/denckring/procedures`), so their numbers stay comparable. `upstream_source` and
`--allow-unreleased-upstream` stay, guarding anyone who points `denckring` at a checkout again.

**Amended 2026-10-05.** The pin is `denckring[en]==0.4.0` (D12). Its verdicts differ from 0.3.1's
on some rows, so a result under one pin is not comparable with a result under the other on those
rows (D12 lists them); the manifest's recorded version tells which a result is.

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
parameter (105 of 127 in 0.3.1 alone). The parameters that define an instance are exactly its
prompt template's placeholders (D6):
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

**Amended 2026-09-30: difficulty levels.** A run is at `--level easy|medium|hard` (default
easy). Easy is the benchmark as it was, byte for byte: the same generator key, instances and
prompts (a test mints the first live run's 44 instances from their seeds and renders its
prompts). Medium and hard append the level to each row's key, so levels draw independently, and
may replace a `(procedure, parameter)` sampler with a harder one (`mint.LEVEL_SAMPLERS`):
lipograms forbid letters weighted by how many everyday lexicon words contain them (hard: only
the eight most frequent), tautograms and homoteleuta draw the rarer initials and finals that
still start or end 20 or more lexicon words, univocalics and bivocalics the vowel sets fewest
words use, liponyms a curated common word (medium) or the Brown Corpus top ten (hard), letter
banks and beaux présents only words whose letters form 20 (medium) or 40 (hard) or more
everyday words, abecedarians one line per letter (a word per letter would need an x word every
26, and no everyday word starts with x), targets of
final letters no word with q (no everyday word ends in q), and targets grow, minimums rise and
windows tighten within schema bounds (a hard window stays at 29 letters or more, where ordinary
prose still fits). Letter difficulty is measured on the drawn lexicon itself (`graded_words()`),
so it needs no outside table. `data/levels.toml` classifies every pool row `open` (22: the model
chooses the length) or `shaped` (22: a form or its parameters fix or bound it, or the vocabulary
is so small or the checker so tolerant of repeats that a floor would measure padding:
`alphabetical_sentence`, `monoconsonantal`, `palindrome`, `semordnilap`, `tautonym`,
`word_ladder`; R47, R51), and an open row at medium or hard carries a word floor of 100 or 300
words (D5, D6). Two templates are known to read slightly stricter or vaguer than their checkers
under a floor, and stay as they are because the template text is catalogue text and changing it
would change easy prompts: `abecedarian` does not say that z wraps to a (the checker wraps;
restarting at the start letter fails), and `paragram`'s "build the sentence" reads as one
sentence though the checker accepts several. A
fixture run is easy only. **Cost:** a level is part of what makes runs comparable, like the seed;
the manifest records it.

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

**Amended 2026-09-30: satisfiability above easy.** A harder draw or a floor inherits no golden
proof, so `data/levels.toml` flags each row's medium and hard setting: `proven` when a golden
case's own text passes unchanged (7 rows: eodermdrome, heterogram, sator_square, sestina,
supervocalic and word_square, and `pangrammatic_window`, whose 26-letter external perfect
pangram fits every window),
`construction` when a mechanical construction does (37 rows), `unproven` otherwise (none). The
constructions live in `witnesses.py`, and a test checks every flag against the checker and the
floor at every draw of 60 seeds per level: a sample, since word draws have too many values to
enumerate. They count as a constructed fixture counts: reachable under the checker's reading.
Most repeat lexicon words chosen letter by letter up to the floor; the checkers accept repetition
and ignore grammar, so such a text proves a setting reachable, not graceful. So that the claim is
not only the checker's, every open row that limits the letters of each word (lipograms, the
vocalics, tautograms, homoteleuta, letter banks, beaux présents) draws only settings that leave
at least 20 everyday words to write with (a hard tautogram's initial starts 20 or more, a
letter bank's letters form 20 or more, 40 at hard); an abecedarian is drawn one line per letter
so that only a line's first word needs the letter, x included;
rows where no draw can (`monoconsonantal`, about ten words per consonant) or where the checker
rewards repeats and non-words (`alphabetical_sentence`, `palindrome`, `semordnilap`, `tautonym`,
`word_ladder`) are shaped and get no floor. Records carry the flag and aggregates split by it (`by_level_proof`), as `by_proof` does
at easy.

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
failed model calls, over all instances. A failed model call is one that failed at the provider
or in transport: the `anthropic` SDK's API errors (`APIError`, which covers connection, timeout
and status errors) and the bench's `ModelCallError` (a connection lost or a content-encoding broken
mid-stream, R55; a stream that ends without its `message_delta`, so without a stop reason; for
the local Ollama backend, an HTTP error status, a transport error or a malformed or unfinished
body; or a test double's simulated failure). Only those are recorded per instance (R22, narrowed by R54, 2026-09-30).
Any other exception from a model call, a `ValueError` or `TypeError` say, is a bug and ends the
run with its journal kept (D7), as a checker bug does: a paid run at `--max-tokens 32000` once
recorded the SDK's client-side refusal of a long non-streaming request as 132 identical errors
and still wrote a result. Publishing both pass figures stops them being
confused, at the cost of two pass numbers per run. Aggregates split by family and by proof
kind (D4). The failure taxonomy maps each `violation.rule` to one of seven classes
(`data/failure_classes.toml`, one-line definitions: excluded letter, letter inventory, word
choice, position, structure, form and count, length); `failure_classes` counts failed scored
reports once per class they show, beside the raw `violation_rules`. A rule the file lacks counts
as `unmapped`, a failed report with no violations as `unclassified`. The manifest records the
file's hash (`taxonomy_version`; `null` before it existed), and class counts compare only
across runs of one version. One exception is stated rather than left to the reader:
`98afdd9f2d379f4f` (2026-10-01) adds only the `transcription` class for the transform rows (R71)
to `4813065184fb4b68`, so the class counts of a constraints run compare across the two. Since denckring 0.4.0 the rule strings are each row's published vocabulary
(`denckring.rules(procedure_id)`, ADR 0059), so the taxonomy reads them instead of scanning checker source (R146).
A test fails on a published rule the file lacks (unmapped) and on an entry no row publishes any more (stale),
and cross-checks the vocabulary against the golden cases' reports, so a row that under-declares fails.
(Until 2026-10-05 a test scanned the installed checkers' source with a resolver for literals, f-strings,
locals and helper parameters; that scanner is removed.) The bench's own word-floor rule is `below_word_floor` (R46:
eodermdrome already emits `too_short`, for a text under two letters); both are class `length`.

**Amended 2026-09-30: the word floor is graded.** An instance with a floor (D2) passes only if
its checker is satisfied and it has at least that many words, counted by the pack's own
segmentation (`LanguagePack.tokenize`: letter runs with internal apostrophes; digits and symbols
are no words; a hyphen or full stop splits) on the extracted text. The record keeps the
checker's `Report` untouched and adds the bench's `length` verdict (`words`, `floor`, `met`); the
score is the checker's times `min(1, words/floor)`. A missed floor is the bench violation
`below_word_floor`: counted in `violation_rules` and as class `length`, and fed back in repair as
its own line (the floor and the count) before the checker's violations, so the cap never hides
it; a repair must meet the floor too. Every pass, score and repair figure above uses this
verdict, which at easy is the checker's alone. Beside them go `checker_pass_at_1` and
`checker_score_at_1` (the checker alone), `length_met_rate` (over scored instances with a
floor), `by_length` (the checker's verdict split `met` / `missed` / `no_floor` / `unscored`), so a
length miss and a constraint miss stay apart, and `by_shape`. Results written before levels load
as easy with these recomputed from their records.

**Amended 2026-10-01: composites (D8).** A composite answer is graded by every component's
checker and the composite floor: it passes when all pass and the floor is met, and scores the
product of the components' scores times the length factor. The record keeps each component's
`Report` untouched (`component_reports`, `report` null). Every rate above reads a composite as
one answer (the joint verdict); `violation_rules` counts its components' violations and
`failure_classes` counts a failed composite once per class its components' violations (and a
missed floor) show. `aggregates.composite` adds `by_k` (pass@1 and score@1 by k),
`component_pass_rate` and `component_score` over scored composites' components (a component
passes when its checker does; the floor is the composite's), `by_row` (each row as a component:
its draws, scored, pass and score) and the draws `mint_composite` made (`attempts`, `redraws`).
Single-row aggregates are unchanged, and the field is omitted when no record is a composite.

**Amended 2026-10-01: transforms (D9).** A transform run's aggregates are the single-row ones
over its transform records (a transform is graded by its row's checker, with no floor), plus
`by_row` (pass@1, score@1 and strict by row); `by_row` is omitted when no record is a transform.
The run is its own suite, so nothing of it enters a constraints aggregate.

**Amended 2026-10-02: lipograms (D10).** A lipogram run's aggregates are the single-row ones over
its records, graded by the checker and the suite's floor, plus `by_size` (instances, pass@1,
score@1 and strict per rung, keyed by the number of letters forbidden) and `mean_forbidden_hits`,
the mean count of `forbidden_letter` violations over the round-0 scored answers the bench failed
(a floor-only failure counts 0; the key is omitted when no answer failed). Both are omitted from
every other suite's JSON. **Amended 2026-10-03 (D11, V1):** beside them goes `letter_avoidance`,
D11's shared metrics over every round-0 scored answer: `hits_per_100_words` with its answer-level
95% interval (`_low`, `_high`, R87) and Garwood's independence-assuming one (`_poisson_low`,
`_poisson_high`), `avoidance_ratio` with its answer-level interval (R88), and the sums they divide
(`answers`, `words`, `hits`, `expected_hits`); and `pass_at_1_low`, `pass_at_1_high`, pass@1's
Wilson interval (R92). All are omitted from every other suite's JSON, and absent from lipogram
results written before them (not recomputed on load).

`repair@k` is built as a conversation (`--repair-rounds K`, default 0: single-turn). A scored
answer the bench failed is repaired with feedback rendered from its `Report` and length verdict
alone: a lead line (its own, "meets the constraint but is too short", when only the floor was
missed), the
score (an unsatisfied one never printed as 1.000), one line per violation with whichever of rule,
found, expected and offset are set (values cut at 200 characters), at most 20 then "... and N
more", and the first prompt's fence instruction. An answer whose extraction is `empty` or
`ambiguous`, at round 0 or in a repair round, gets a fixed format message instead (R41): what was
wrong (no text to check; more than one fenced block, or one never closed), then the same fence
instruction. Both are versioned (`FEEDBACK_TEMPLATE_VERSION`) and English only. A chain ends at
the first satisfied attempt, a `refused` one, a model error or an answer that stopped at
`max_tokens`, or after K rounds (R44: a cut-off answer is not a format fault, "never closed" would
be false, and every retry would burn a round). Earlier answers
go back to the API exactly as it returned them, thinking blocks included, and the history is only
appended to; those blocks stay out of the result JSON.
`repair_at_k[k]`, k = 0..K, is over the instances scored at round 0, so `repair_at_k[0]` is
`pass@1` and the list never falls. `repair_at_k_strict` (R42) is over all instances, so its `[0]`
is `pass@1 strict` and it never falls either; it is the one that credits a format repair, since
an instance unscored at round 0 is outside `repair_at_k`. A repair that ends unscored stays a
failure and is counted (`repair_unscored`), as are repairs that stopped at `max_tokens`
(`repair_truncated`). Round 0's tokens stay in `tokens_in`/`tokens_out` and the repairs' are
counted apart, so a run with repairs compares with one without. **Cost:** each round is one more
call for every instance still unsatisfied, up to `(1 + K)` times the calls of a single-turn run.

**Cost:** `rule` strings are explicitly *not* stable upstream (the README says so).
The taxonomy must therefore be built as a mapping this repository owns, and
expected to need maintenance across `denckring` releases.

### D6. Prompts come from templates, not from a model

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
language they declare. The wrapper exists in English only, so Phase 1 runs in English only.
Since the 2026-09-30 amendment below, Tier C waits on templates written by hand in the bench
(`prompts.<lang>.toml`), not machine-translated and not upstream.

**Amended 2026-09-30: the bench owns its prompt templates.** The English templates now live in
`src/denckring_bench/data/prompts.en.toml`, copied byte for byte from the audited catalogue at
upstream `10f4afb` (`feature/hint-audit`) for every row registered both there and in 0.3.1 (127
rows), and rendered by the bench's own `templates.render_hint` with `prompt_hint`'s rules:
values validated as `check` validates them, lists joined by ", ", a `None` placeholder refused,
no fallback between languages. Before the dependency switched, that renderer equalled
`denckring.prompt_hint` on every pool row at 50 seeds and every fixture instance (2232
renderings), and a test reproduces all 44 prompts of the first full live run exactly. The
composite `multiple_constraint` is refused rather than rendered (ruling R19 is not carried
over): it is not in the pool. Why: a benchmark should not wait on a library release to change a
task statement, and 0.3.1's own hints are the untemplated text D2 cannot use. Cost: a template
can drift from its checker's semantics without upstream's review. The guards that protected the
hints upstream now run here, against the bench's text and the installed checkers: every
placeholder names a parameter of its row; no example a template offers (a quoted literal that
is not a placeholder, a phrase after "such as", "as in", "e.g.", "for example", "for instance"
or "like", or "as X spells/becomes/reads/turns into Y") passes its checker alone, judged on
defaults, golden-case params and the bench's own instances; every template of a row with a
`clause` unit names every mark at which the checker ends a clause; and every parameter of a
templated row is a placeholder or is listed, with its reason, in the bench's
`data/prompt_omissions.toml` (seeded from upstream's `UNSTATED_PARAMS` and `hint_omits` at
`10f4afb`), so a new checker parameter fails the gate until the bench decides about it. denckring's own hints remain
its business; improving them (PR senzelden/denckring#34) no longer changes this benchmark.

**Amended 2026-10-05: a reading policy is excused by its published role (denckring 0.4.0;
rulings R143, R144).** Every params field now publishes its role in its JSON Schema
(`x-denckring-role`, `describe(...).params`). A parameter left unstated is excused by its role
alone only when the role is `policy` (it decides how the checker reads the text, not what the
writer is asked to do) or `apply_only` (`check` never reads it): neither changes what the template asks the writer to
do (`templates.role_excused`). A policy's default can still change a verdict, so where the bench
relies on one, a dedicated test holds it: N+7's `ambiguous_nouns` reads a supplied dictionary
strictly by default (R137), held by `test_n_plus_7_reads_its_printed_dictionary_strictly_by_default`. Every other role keeps a reason in
`prompt_omissions.toml`, because the role does not say whether the default is the strict
state or whether the template states it: a `leniency` defaults to its strict state, a `switch`
may default on (`eodermdrome.min_letters` is 2), a `tolerance` or `budget` bounds what passes.
So a new checker parameter of any role but those two still fails the gate until the bench
decides about it, as above. A strict default on a row the bench draws is stated in its
template and held to the checker by a test (eodermdrome's two-letter floor, in
`PROMPT_TEMPLATE_VERSION` "5"); on a row it does not draw, the reason says the template does
not state it and why the row is not drawn. A guard fails an entry a role already excuses. The
"house omission" `fold_diacritics` and `ambiguous_nouns` below are now role-excused policies.

**Amended 2026-09-30: the floor is the wrapper's.** An instance with a word floor (D2) gets one
more wrapper line between the rendered template and the fence instruction, "Write at least N
words (numerals do not count)."; the templates never state a length, so they stay the catalogue text. An easy prompt has
no such line and is byte for byte what it was.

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
(`max_tokens` and `effort`); `backend` (`anthropic`, `ollama` or `fake`, with what reproduces a
local model, below) and `call_seed_rule` (how each call's seed was derived, `null` when the
backend takes none); the run `seed`, `n`, `lang` and `origin` (`minted` or `fixture`;
a fixture run records `n` as `null`, and its instances do not depend on the seed);
`prompt_template_version`; `repair_rounds` and `feedback_template_version` (`null` when
`repair_rounds` is 0); `word_source` (distribution, version and filter of the lexicon words
are drawn from, `null` for a fixture run); `limit`; `started_at` (UTC, ISO 8601); and
`python_version`. `prompt_template_version` covers the wrapper and, since 2026-09-30, the
template file (D6): a test pins it to the file's SHA-256, so editing a template fails the gate
until the version is bumped. The text moved unchanged, so it stayed `"1"`; the word-floor line
made it `"2"`, naming numerals `"3"`, and R51's two rows losing their floor `"4"` (all 2026-09-30);
since no easy prompt carries that line, a test holds easy prompts equal to the ones recorded at
`"1"`. The manifest also records `level`, the open rows'
`word_floor` (`null` at easy) and `levels_version`, the hash of `data/levels.toml`; each record
carries its instance's `level` and `word_floor`, its `length` verdict, its row's shape and its
level proof flag (all absent, and read as easy, in results written before levels).
`FEEDBACK_TEMPLATE_VERSION` is `"5"` since the floor-only lead (`"4"` added the floor line). Each instance's own seed comes from the run seed, and each per-instance record
keeps its parameters, prompt, completion, extraction and full `Report`, and under `repairs` the
same for each repair attempt, feedback prompt included; it is journalled once its chain ends.
`denckring_provenance` is `Report.provenance` without `fold_diacritics`. That field is the
policy one check applied, a check parameter that is `null` where a procedure compares no letters,
so it differs between rows of one healthy run. It stays on each record's `Report`. Two scored
records whose remaining provenance differs make the run fail rather than publish a mixed number.
So that such a failure, a checker bug, a model-call exception that is not an API error (D5, R54)
or a Ctrl-C does not discard completions already paid for,
`run` appends the manifest as known before the first model call and then each record, as it
lands, to `<out>.jsonl`; the CLI removes that journal once `<out>` is written. A record is
journalled when its repair chain ends, so a crash mid-chain loses that one instance's attempts.

A composite run (D8) records `compose` (k), `composition_version` (the hash of
`data/composition.toml` together with the drawing constants, `composition.drawing_constants()`:
attempts, redundancy share, usable words, frame draws, pair share, witness length, sizes, and
`COMPOSITE_DRAW_VERSION`, the version of what the drawing code makes of a seed: a committed
snapshot, `tests/data/composite-snapshot.json`, records the first composites of seed 1 at each
size and level, JSON and prompt, so a change to the draw, `compose`, `condition_frame` or a frame
construction fails the gate until that version is bumped, and the hash moves with it; the
checkers are pinned by the denckring provenance) and `composite_template_version` (the composite wrapper and feedback,
ruling R61, `"1"`); a single-row run omits all three, so its manifest, like its records, is the
pre-composite JSON byte for byte. A composite record's `instance` is the composite: its
components, `lang`, `level`, `seed`, `word_floor` and `attempts`. A result whose records do not match
its `compose` (a single row under k > 1, a composite under none, or a composite of another k)
is refused when it loads.

A lipogram run (D10) records `suite` (`"lipograms"`), `lipogram_template_version` and
`lipogram_constants` (`lipograms.drawing_constants()`, the lexicon's SHA-256 included);
`word_floor` is the suite's 150 (ruling R79) and `word_source` the whole everyday lexicon
(`len1-1000`). Every other run omits the two lipogram fields; a lipogram manifest refuses a level
above easy and a `compose`. Its `prompt_template_version` covers only the fence instruction; its
feedback is the constraints suite's, so `feedback_template_version` covers all of it. A lipogram
record's `instance` carries `suite: "lipograms"`.

A transform run (D9) records `suite` (`"transforms"`) and `transform_template_version` (the
source label, the transform feedback, `data/transforms.<lang>.toml` and the drawing constants,
pinned by a test, and the drawing code, held by a committed snapshot; `"2"` since N+7's fillers
are no nouns, the slenderizing letter is weighted and the feedback is R73's, `"3"` since the
feedback's offsets point into the model's own text, `"4"` since the drawing constants cover the word data's content, `"5"` since denckring 0.4.0: N+7's
template states the copy rule, the strict dictionary reading is upstream's default, and answers are
graded as extracted; R137, R141, R142), `word_floor` null and `word_source` with the N+7 dictionary's noun list named; a
constraints run omits both fields, so its manifest is unchanged byte for byte. A transform
record's `instance` carries `suite: "transforms"` and its `source` among `params` (a constraints
instance omits `suite`). A result whose records are of another suite than its manifest's is
refused when it loads. In a transform run `prompt_template_version` covers only the fence
instruction, the one part of the constraints wrapper a transform prompt reads, and
`feedback_template_version` only the format messages; the rest of a transform's prompt and its
score feedback are `transform_template_version`'s.

`bench_source` is this repository's own `git rev-parse HEAD` and whether
`git status --porcelain` was non-empty, `null` when the bench is not run from its own git
checkout (an installed copy inside another repository's tree records nothing rather than that
repository's commit). Together with `upstream_source` it says which code measured a number;
commit before a live run so `dirty` is false.

`upstream_source` is `null` for a released install. When `denckring` is installed from a path,
an editable checkout, a VCS URL or an archive (it has a PEP 610 `direct_url.json`), it records
that direct URL and, for a local git checkout, `git rev-parse HEAD` and whether
`git status --porcelain` was non-empty. A number measured on unreleased code then says which
code. Because it spends money on that code, a live run refuses such an install unless given
`--allow-unreleased-upstream`; a `--fake` run needs no flag and records the field all the same.

Every request is streamed (R53, 2026-09-30) and read back with the SDK's `get_final_message()`,
so any `max_tokens` works: the SDK refuses a non-streaming request it estimates will run past ten
minutes. The final message is the accumulated `Message` the non-streaming call returns, so text,
stop reason, refusal category, usage, model and the content blocks replayed in repair (thinking
included) are unchanged; latency still measures the whole call, first byte to last. A stream
that ends cleanly but before its `message_delta` has no stop reason; it is a failed call, not a
partial answer. The live client retries each request up to 6 times (R56, `MAX_RETRIES` in
`models.py`; the SDK's default is 2), so a short overload burst across hundreds of calls is
waited out rather than recorded. The manifest does not record this setting: it is fixed in code
and covered by `bench_source`, and recording it would take a manifest field wired through `run`.

There is no temperature, since the default model rejects non-default sampling, so `effort` is
the recorded knob. The CLI sends it explicitly (`high` unless `--effort` says otherwise), since
the API's own default depends on the model. There is no refusal fallback either. A refusal is recorded as a refusal with
its category, never rescued by a second model, because a fallback silently changes the model
being measured. The cost is lower coverage, which the extraction-failure rate (D5) shows.

**Local models through Ollama (2026-09-30, rulings R57, R58).** `--backend ollama` runs a model
served by a local Ollama server (`--ollama-url`, default `http://localhost:11434`) through its
native `POST /api/chat`, not streamed. The bench sets no temperature, top_p or top_k, so each
model's own defaults apply (R57). It does set `options.seed` to the instance's seed on every call
of an instance's chain, repairs included (a fixture instance has none, so a stand-in is derived
from its procedure, language and params: `run.CALL_SEED_RULE`, recorded as `call_seed_rule`);
`options.num_predict` to `--max-tokens`, which bounds thinking and answer together; and
`options.num_ctx` to `--num-ctx` (default 32768). Ollama's own default context is a few thousand
tokens and would silently drop a conversation's start, so the CLI refuses a `num_ctx` below
`--max-tokens` + 1024 or above the model's trained context length, and an answer whose prompt
and generated tokens fill `num_ctx` is a failed call, not a graded answer. `--think` sends
`think: true` and needs the model's `thinking` capability (`/api/show`, R58); a thinking-capable
model otherwise gets `think: false`, and one without the capability no `think` field. Thinking is
neither graded nor replayed: a repair turn sends earlier answers' `content` only. `done_reason`
`stop` is `end_turn` and `length` is `max_tokens` (so `truncated` counts it); any other, or an
unfinished answer, is a failed call. Tokens are Ollama's `prompt_eval_count` and `eval_count`;
the latter includes thinking (verified against the server). Whether `prompt_eval_count` counts
a conversation prefix still cached from an earlier call is unverified, so a repair turn's input
tokens may be lower than it sent. `--num-gpu N` (ruling R59, 2026-10-01) sends
`options.num_gpu`, the layers offloaded to the GPU; unset, the model's own setting applies
(apertus-8b's Modelfile sets `num_gpu 0`, CPU only). The manifest's `backend.ollama` records the
URL, the server version, the model name and weights digest, family, parameter size and
quantisation (`/api/tags`), its context length, capabilities and Modelfile `parameters`
(`/api/show`, the raw string, `null` if none: the sampling defaults the server applied, since
the bench sets none), `think`, `num_ctx` and `num_gpu` (`null` when unset); `sampling.effort` is
`null`, since Ollama has no effort. A local run spends no money,
so it needs no `--allow-unreleased-upstream`. A seed makes an answer repeatable only on the same
server version, weights and hardware.

**The timestamp belongs here and deliberately not on the `Report`.** A verdict is
reproducible from versions and a seed; a clock adds nothing you can re-run from, and
stamping one would make the same input produce a different object every time, which
costs equality, caching and the round-trip tests. A benchmark *run*, unlike a
verdict, genuinely is an event — it happened once, against model weights that may be
withdrawn or silently revised — so the time is part of what makes it citable.

A published number that cannot be reproduced from its own metadata is an anecdote.

### D8. Composition: one text, several constraints at once (added 2026-10-01)

**Why.** Sonnet 5.5 passes 0.81 of single-constraint instances at easy and at hard, is
saturated (3 of 3 at both levels) on 25 of the 44 rows, and its failures are slips, not
misreadings: one to five stray letters in a fluent text, independent of length (median three
violations per failing answer at both levels), all fixed by one or two repair rounds. A longer
text or a bigger parameter asks for more of a skill it already has. What the literature and the
library both offer is conjunction: the text must satisfy several checkers at once, so the
constraints compete for the same words and positions.

**Composition is the bench's, not upstream's `multiple_constraint`.** That row scores a pair 0,
0.5 or 1, keys its parameters by procedure id (so a row cannot appear twice) and has one
template sentence over the ids. The bench instead checks each component with its own checker
and its own rendered template, which keeps D5's continuous score, the failure taxonomy and a
per-component verdict, so a result says which constraint broke.

**The axis.** `--compose k`, k in {1, 2, 3}, default 1. At k = 1 the benchmark is unchanged,
byte for byte, as levels left easy (a test keeps the recorded live run's prompts). Composition
is orthogonal to `--level`: a composite's components are drawn with the level's samplers. A
composite run draws as many instances as a single run at the same `n` (pool rows × n), so
costs compare.

**What composes.** `data/composition.toml` gives every pool row a role, with a one-line reason:
- `lexical`: the checker constrains each word alone (lipogram, univocalic, bivocalic,
  consonantal lipogram, tautogram, homoteleuton, prisoner's constraint, …). The test
  of word-locality is mechanical: the row's checker passes each admissible word alone, and
  every text joined from admissible words.
- `frame`: the checker constrains lines, sentences or positions and is built from a vocabulary
  (acrostic, telestich, anaphora, epistrophe, sentence length, …).
- `solo`: not composed (fixed forms, word-or-phrase answers, whole-alphabet rows such as
  pangram or abecedarian, which contradict any letter exclusion; liponym, which removes one
  word, so the redundancy rule below always rejects it).
A composite is k distinct rows, at most one of them a frame, the rest lexical. Each lexical
component must remove at least a tenth of the everyday words the other components admit;
otherwise it is redundant (forbidding `a` beside a univocalic in `e`) and the draw is redrawn.
A frame admits every word, so a lone lexical component beside a frame must remove a tenth of the
whole everyday lexicon (ruling R65).

**Frames are drawn conditioned on the lexical components (ruling R63).** A frame's parameters
are drawn with its own samplers at the level; when the composite then has no witness (an
acrostic target holding the forbidden letter, an anaphora opening outside the univocalic's
vowel), they are redrawn from a generator seeded with the components' keys, at most 20 draws
(`composition.condition_frame`), before the whole draw counts as failed. **Cost:** in a
composite a frame's targets and fixed words avoid what the lexical components forbid, so its
parameter distribution differs from a single run's; per-row results as a component are not
comparable with that row's single-run results on parameters.

**Every instance is proven, not a sample.** When it is minted, a composite builds its witness:
the lexical components' admissible everyday words intersected (at least `MIN_USABLE_WORDS`,
20, as for single open rows), handed to the frame's construction or joined as prose; the
witness must pass every component's checker and the floor. A draw with no witness is redrawn
from the same seeded generator (at most 100 attempts; the count is recorded per instance and
summed in the aggregates). A test lists, for every allowed (frame, lexical) pair, the share of
60 seeds per level that yield a witness; a pair under one half is excluded in the data file
with that share as its reason, so no shape is quietly redrawn away. The proof is a construction,
so it carries D4's caveat: reachable under the checkers' reading, with real vocabulary to spare.

**Prompt, grade, repair.** The wrapper says the text must meet all the numbered constraints at
once and lists each component's rendered template, then, where a floor applies, the floor
sentence and then the fence instruction, in a single row's order (`COMPOSITE_TEMPLATE_VERSION`, separate from
`PROMPT_TEMPLATE_VERSION`, which single-row prompts keep). A floor applies only when every
component is an open row. A composite is satisfied when every component is and the floor is met;
its score is the product of the components' scores times the length factor. Repair feedback
lists violations under their constraint's number. The record keeps every component's `Report`
untouched.

**Aggregates.** pass@1 and score@1 by k, the mean component pass rate beside the joint pass rate
(the gap is the cost of conjunction), pass rate per row as a component, failure classes over
component violations, and redraw totals.

**Cost.** A composite's difficulty is partly its rarest skill: a lipogram in `e` with anything is
at least as hard as the lipogram. The per-component rates are what keep that visible.

**Built 2026-10-01 (K1: data and witnesses).** `data/composition.toml` and `composition.py`. Of
the 44 pool rows 8 are lexical, 13 frame (`witnesses.FRAMES`, which build the single-row witness
unchanged when given no vocabulary) and 23 solo; monoconsonantal is solo because its ten or so
words per consonant are under 20 alone. Charade and semordnilap are word-local too and stay solo
for their forms (ruling R70): charade's template asks for one line, which contradicts a frame's
lines or a floor; semordnilap's asks for a list of words and nothing else. A row's admissible words are read from one check of the
lexicon, a word per line, by the violations' offsets; the word-locality test confirms that equals
the word-by-word verdict at three draws per level. `compose` refuses a redundant draw, conditions
the frame and builds the witness; a pair's share counts a seed as yielding when it succeeds. The
exclusions below a marker line in the data file are generated (`python -m
denckring_bench.composition`), each with its commonest cause as the reason. With the conditioned
draw, 63 of the 132 (frame, lexical) and lexical pairs are excluded at one level or more, leaving
86, 97 and 79 allowed pairs and 96, 134 and 89 allowed three-row shapes at easy, medium and hard;
every frame row appears in some allowed pair at every level.

**Built 2026-10-01 (K2: the pipeline).** `composition.mint_composite(k, lang, seed, level)` first
draws a row uniformly among the rows that appear in some allowed shape at the level (within the
run's rows; ruling R68), then for each draw a shape uniformly among the allowed shapes holding
that row and one draw seed from which each component is minted (each row's generator is keyed
by its own id), and `compose`s it. A refused draw keeps the first row and redraws the shape and
the seed (ruling R69), at most 100 times, then the run fails, so a row whose composites often
fail to compose is not drawn less often. **Cost:** every eligible row leads equally often, but
shape frequencies are not uniform: a row in few allowed shapes makes each of them likelier, and
a row's total draws as a component still grow with the shapes it can join (`by_row` reports
them). The i-th composite's
seed is `run.composite_seed(seed, k, i)`. A composite's components are numbered in shape order
(row ids sorted). Its record's row fields describe the composite: family the components'
families joined by `+`, `row_external_proof` false, shape `open` only when every component is,
and level proof `construction` above easy. The witness fake answers each composite with its
witness, uncut; `fakes.breaking_fake` breaks exactly one lexical component.

### D9. Transforms: rewrite a given text by a mechanical rule (added 2026-10-01)

**Why.** A constrained-writing task lets the model choose its words; a transform does not. The
answer to "delete every t from this passage" is unique, and it exercises character-level
bookkeeping across a long input, which tokenisation makes hard and which no pool row asks for.

**The source channel (D2's stated blocker).** A transform instance carries a source text,
generated from the instance's seed as lines of eight everyday lexicon words: deterministic from
the lock file, unmemorisable, and free of licensing. Source length is the level: 40 words at
easy, 120 at medium, 300 at hard. The prompt shows it in a labelled block after the task;
extraction reads only the model's reply.

**Rows.** `slenderizing`, `boustrophedon`, `every_nth_word`, `column_reading`, `haikuization`
and `n_plus_7`. N+7 prints its dictionary (a seeded list of 30 to 60 nouns, which the source
draws its nouns from) and leaves `ambiguous_nouns` unset: since denckring 0.4.0 a supplied dictionary
is read strictly by default, which is what the bench needs because upstream's default dictionary is
invisible to the model and its free mode passes the source unchanged (until 2026-10-05 the bench set
`"strict"` itself, as `transforms.FIXED_PARAMS`; R137). A row whose
`apply` output fails its own checker on synthetic sources is dropped, with the evidence. Rows
whose checker passed a copied source (`anagram`, `transposal`, `homovocalism`, `cut_up`, …; at 0.3.1,
since denckring 0.4.0 they refuse a copy by default, ADR 0055, and stay out as the 14 source rows D12
lists) or needs text the model cannot see (`definitional_*`) stay out.

**Templates.** Bench-owned, in `data/transforms.en.toml`, each stating the rule exactly ("keep
the 3rd, 6th, 9th, … words of the source and nothing else"), since the catalogue's prose is
looser than the checkers (`haikuization`'s says rhyming words; its checker wants each line's last
word). The template guards of D6 apply to them.

**Proof.** `denckring.apply` is the witness, checked at minting; a mismatch is an error, never a
redraw.

**The suite.** `--suite constraints|transforms` (default `constraints`). Transforms are their own
headline, never mixed into the constraints pass rate, and are not composed. Positional checkers
compare index by index, so one dropped word lowers the rest of the score: pass@1 is the number to
read, score@1 is reported but harsh (superseded for scoring by D12: since 0.4.0 they align the two
texts, so a dropped unit costs one unit).

**Built 2026-10-01 (T1).** `transforms.py`, `data/transforms.en.toml`. All six rows are kept:
at denckring 0.3.1 and again at 0.4.0 (`PROOF_SEEDS` in `tests/test_transforms.py` holds both facts every gate), for 60 seeds per level, every minted instance's `apply` output passes its
checker and a copied source fails it (a test holds both). The source is `SOURCE_WORDS[level]`
words from the same everyday lexicon `mint` draws targets from (4 to 8 letters), in lines of
eight, the last line holding the remainder (300 words leave a line of four, so a column past
four skips it, as the template says). Each row is seeded with its own `rng_key`; the source is
drawn first, then the parameters: `every_nth_word`'s n in 3 to 10, `column_reading`'s column in
1 to 8, `n_plus_7`'s offset in 3 to 11, and `slenderizing`'s letter from its source's letters
weighted by occurrence, so a copy never passes and a near-copy (a letter met once or twice) is
rare. N+7 first draws a sorted dictionary of 30 to 60 nouns (the pack's noun list within that
lexicon); each source line holds two of them and its other words are no pack nouns at all, so
every noun in the source is printed (a test holds it at 60 seeds per level). The template states
the rule over "the word list", since that is what the checker reads.
`source` is the suite's channel parameter (`mint.CHANNELS`): required, never a placeholder,
shown by the wrapper as `Source text:` and a fenced block between the task and the fence
instruction. D6's guards run on the transform templates (ruling R62): every placeholder names a
parameter, every parameter is stated, listed in `prompt_omissions.toml` (`source` and `allow_identity` are
house omissions) or excused by its published role (`ambiguous_nouns` and `fold_diacritics` are
`policy`, R143), and no example a template offers
passes an instance's checker on that instance's own source (transform omissions are `[house]`
and `[transforms.<id>]` only, never the constraints hints' `[rows.<id>]`). Transform repair
feedback (ruling R73) gives the rule and the checker's offset per violation, never an `expected`
or `found` value, which for a transform is the answer itself; a violation the checker places
nowhere is counted per rule: since 0.4.0 that is only boustrophedon's `missing_part` and
`invented_part` and N+7's `unchanged` (R140); `wrong_word`, `wrong_letter`, `extra_*` and
`missing_*` are all placed. The checker's offsets are into the answer as extracted, and the feedback
passes them on unchanged. A transform answer is graded as extracted, with no line stripped: ruling
R74 (each line stripped of the whitespace at its edges, with `transforms.raw_text_offset` mapping
offsets back and `transforms.graded_text` reproducing the graded text) **is superseded by R141**,
because denckring 0.3.2 strips turned lines itself and gives the same verdict on edge whitespace. A transform record's shape is `shaped` and
its level proof `construction` above easy, as a composite's. The rules only transform rows emit
are the failure class `transcription` (ruling R71; a rule a pool row emits too, `wrong_letter`,
keeps its class). A committed snapshot (`tests/data/transform-snapshot.json`: every row and level,
two seeds, params and prompt, with the text the version pin covers) records the version it was
written at and an append-only history of its content's digest per version. Any change to the
source, the draws, the prompt or the pinned text fails the gate; the snapshot's writer refuses
new content under a version the history records, so it cannot be rewritten without the bump, and
a bump alone fails too. The composite snapshot (D7) works the same way. Since version 4 the drawing constants carry a digest of the word data the sources and N+7 dictionaries are drawn from, so new upstream word data fails the pin and cues the bump, as the lipogram suite's (D10) does.

**Unfenced answers (ruling R75).** Every word counts in a transform, so a bare (unfenced) answer
with any commentary always fails, and is counted as scored, not as a format failure, so no format
repair is offered. That is a failure of following the format, not of the skill, and it may hit
local models more often than Sonnet. **Risk:** it deflates a model's transform pass@1 for a
reason that is not the skill. **Mitigation:** a transform run's aggregates carry
`pass_at_1_fenced`, pass@1 over the fenced answers alone, beside the headline, and the summary
prints it with the fenced and bare counts. The summary also prints the commonest violation rules
instead of the failure classes and the shape line, since a transform's shape is always `shaped`
and its classes almost all `transcription`.

### D10. Lipograms: a ladder over the forbidden set (added 2026-10-02)

**Why.** Composition, prosody and transforms gave no measurable headroom above Sonnet 5.5
(Validation, 2026-10-01 and 2026-10-02): its failures stay on letter avoidance, at any length
and in any combination. A 30-call probe found the lever: forbidding two to four letters at once
drops Sonnet to 2 of 9, every failure a handful of stray letters in 150 words. The suite makes
that a measured ladder, graded by the same deterministic checker the pool already uses.

**The suite.** `--suite lipograms`. Each instance forbids a set of 1, 2, 3 or 4 letters (the
set size is the rung); a run mints `n` instances per rung from the instance seeds, so the rows of
the plan are the four rungs. The checker is `consonantal_lipogram` with `forbidden` set to the
letters: it accepts any letter string, vowels included, and folds accents. The suite is its own
headline, never mixed into the constraints pass rate, not composed, and not levelled: it runs
at `easy` only, and its length is its own.

**The draw.** Letters come from the nine commonest English letters, `etaoinshr`, vowels
included, drawn without replacement from the instance's seeded RNG. A set is redrawn (seeded,
at most 100 attempts) while it leaves fewer than `MIN_WORDS_LEFT` = 250 everyday words (the
bench's lexicon: `graded_words`, band ≤ `WORD_BAND`); the probe's e+i+s+t, which Sonnet met
twice in three, leaves 277. The floor is a writability proxy, not a proof: some sets above it
may still be unwritable as prose, and the run's per-rung rates are read with that caveat.

**Length.** Every instance asks for at least `LIPOGRAM_WORDS` = 150 words, counted and enforced
as an open row's floor (`levels`: `below_word_floor`, score scaled by `min(1, words/floor)`).
Without a floor the shortest answer wins.

**Template.** Bench-owned, in `data/lipograms.en.toml`, versioned by
`LIPOGRAM_TEMPLATE_VERSION`: "Write a passage of at least {words} words (numerals do not count)
that never uses {forbidden}, in any case or accented form." The parenthesis is the counting
rule the levels' floor line states (ruling R82: digits hold no letter, so they are a lipogram's
natural escape, and a floor counted without them must say so). The wrapper names each letter quoted, never as the
raw string: `the letter "r"` for one, `any of the letters "e", "t"` for more (ruling R77, so a
one-letter prompt reads naturally). D6's guards hold the template to the checker.

**Proof (D4).** A construction: everyday words free of the set, repeated in a seeded order to
the floor, pass the checker and the floor at minting. A mismatch is an error, never a redraw.

**Aggregates.** The single-row ones over the suite's records, plus `by_size` (pass@1 and
score@1 per rung) and the mean count of forbidden letters per failed answer, the probe's most
telling number (since 2026-10-03 beside D11's hits per 100 words and avoidance ratio). Repair feedback is the constraints suite's: a stray letter's `expected` and
`found` give no answer away.

**Built 2026-10-02 (L1: minting, template, proof).** `lipograms.py`, `data/lipograms.en.toml`.
The lexicon is `mint.lexicon` (3973 words at denckring-en-data 0.3.1); at it, every 1-, 2- and
3-letter set clears the floor and 113 of 126 4-letter sets do. The draw is `rng.sample` over
`LETTERS`, kept in draw order, from the suite's own generator
(`"{seed}:lipograms:{size}:{lang}"`: no row is named `lipograms`, and each rung draws apart); a
set below the floor is redrawn from the same generator. The witness is the set's free words,
shuffled by a generator keyed on the instance's, cycled to 150 words. `{words}` is a suite
placeholder (ruling R76): `templates.SUITE_PLACEHOLDERS` lists, per suite, the names its
templates may use that are no checker parameter, filled from `render_hint(..., stated=...)`;
only `lipograms` has one (`words`), and a test holds that none shadows a parameter, so D6's
"every placeholder names a parameter" is unchanged for the other suites. The letters render
through `templates.SUITE_SHOW` (`show_letters`, ruling R77). A lipogram instance is `suite="lipograms"`,
minted, easy, `params == {"forbidden": ...}` and `word_floor` unset: the floor is the suite's
constant, which the run enforces. Its omissions are `[house]` and `[lipograms.<id>]` (none
needed: `fold_diacritics` is excused by its `policy` role, R143). `LIPOGRAM_TEMPLATE_VERSION` "2" is pinned to the
template file, the drawing constants (a SHA-256 of the lexicon's words included, so new upstream
word data cues a bump) and `show_letters`, with `tests/data/lipogram-snapshot.json` (each size,
seeds 1 and 2) as D9's.

**Built 2026-10-02 (L2: the run).** `--suite lipograms` runs `lipograms.lipogram_rows` (the one
row, its proof never external) through `plan_instances`: `n` instances per rung, rungs in order,
each `mint_lipogram(size, lang, instance_seed(seed, i))`; a level above easy, `--compose` and
`--fixture-params` are refused by the plan and the CLI. Rulings:
- **R78, the floor stays off the instance.** `Instance.word_floor` stays `None` (the levels'
  field, which no easy instance has), and `manifest.floor_of(task)` gives the floor an answer is
  graded against: `LIPOGRAM_WORDS` for a lipogram, `word_floor` otherwise. Grading, `by_length`
  and the length verdict go through it, so constraints and transforms are unchanged.
- **R79, the manifest's `word_floor` is 150.** It says which floor the run's answers met; the
  field has said "the floor open rows had" since levels, and every lipogram instance is open.
- **R80, repair shows the raw letter string.** The constraints feedback prints the checker's
  `expected`, `any letter outside 'et'`, though the prompt quotes each letter. Accepted: it names
  the rule the prompt stated and gives no answer away.
- **R81, shape `open`** from the suite rather than `levels.toml`; the summary leaves out the
  shape and level-proof lines, which would say nothing for the suite. (Its level proof was
  `construction`; R83 supersedes that.)
- **R82, the prompt states how the floor counts.** The template says "(numerals do not count)",
  the levels floor line's wording (a test holds the two equal), since `count_words` drops digits;
  `LIPOGRAM_TEMPLATE_VERSION` "3", snapshot history appended.
- **R83, level proof `None` at easy**, as a transform records and the field documents: the
  witness is the existence proof, which `by_proof` shows as `constructed`.
`fakes.witness_fake` answers with `lipograms.witness`, so a fake run passes everything;
`fakes.stray_letter_fake` adds one forbidden letter to it, so every answer fails with one hit. The
summary prints the suite and floor, pass@1 by size, the mean forbidden letters per failed answer
and the failure classes beside the headline and extraction failure rate. A draw that finds no set
(`NoLipogramDraw`) ends the CLI before any call with an error line, nothing written. The taxonomy
scans the suite's row in its own right (`taxonomy.lipogram_rules`), and a test holds the checker,
as the suite calls it, to count every letter of `LETTERS` in lower case, upper case and an
accented form, since the checker documents `forbidden` as consonants.

### D11. Vigilance: length, counting, scope and self-correction (added 2026-10-03)

**Why.** D10's runs say what Sonnet 5.5 fails: per-word letter vigilance. It slips about 1.5
forbidden letters per 100 words, evenly through the text, on common words, whatever the thinking
budget; answers of 200 words or more passed 0 of 16. D11 builds every axis that research round 2
(2026-10-03) ranked as testing that weakness, each deterministic and each proven satisfiable at
minting, so a paid probe of each can decide what stays in the headline. The user asked for all of
them to be built (2026-10-03); none has been probed live yet, and the Validation section will say
which survive.

**Shared metric (all letter-avoidance suites).** Beside pass@1 (the headline, with its Wilson
interval), every suite whose failures are forbidden letters reports **hits per 100 words** over
all scored answers (with a Poisson interval) and the **avoidance ratio**, 1 − hits / expected hits,
where expected hits are the answer's letter count times the summed English frequency of the
forbidden letters (a published letter-frequency table, cited in `data/letter_frequencies.toml`).
The ratio is comparable across sets and has a meaningful zero (a model ignoring the constraint).
The baseline is generic English by intent, not the model's own unconstrained prose: one fixed
scale for every model and set, so the zero means the same for all; it is a comparable scale, not
a calibrated probability (R88).
D10's `mean_forbidden_hits` stays for comparison with earlier runs.

**1. The length ladder (lipogram suite).** `--ladder size` (the default: D10, byte-identical) or
`--ladder length`: two-letter sets drawn as D10 draws them, at 75, 150, 300 and 600 words, each
with a window of [W, ⌈1.1·W⌉] words, so a model cannot pad or run long. Above the window is the
bench's `above_word_ceiling` (class `length`), as `below_word_floor` is below it. Aggregates add
`by_length` (built as `by_words`, R96) and the fitted per-word slip rate λ (maximum likelihood
over all scored answers' hits and words) with W50 = ln 2 / λ, the length at which pass@1 would be
one half. W50 assumes a constant per-word slip rate (Poisson in length); the paid probe compares
hits per 100 words per rung (`by_words`) first, and trusts W50 only if they agree.

**2. Chronograms at length.** `--suite chronogram`: "at least W words whose Roman-numeral letters
total exactly Y", W in {100, 150}, Y drawn from 1000 to 3000, checked by `chronogram(year=Y)` and
the floor. Proof: a seeded construction from numeral-free lexicon words plus a dynamic-programming
choice of valued words summing to Y, checked at minting. Reports the total's distance from Y.

**3. The vigilance suite.** `--suite vigilance`: the whole-alphabet letter rows at a 150-word floor:
`univocalic` (vowel a, e, i or o; u leaves too few words), `bivocalic`, `letter_bank` (banks of 8
to 10 common letters, each leaving at least 100 lexicon words), `prisoners_constraint` and
`tautogram`; `serial_lipogram` joins without a floor (its 26 parts fix the length). Each row's
existing sampler, template and witness, with the suite's floor; aggregates `by_row`. (Amended
2026-10-03, R110: every draw leaves at least 100 lexicon words, so tautogram's initial is
narrowed too.)

**4. Feedback modes for repair.** `--feedback located|count|blind` (default `located`: today's
feedback, byte-identical). `count` gives the score and the number of violations per rule and no
positions or values; `blind` says only that the text breaks the constraint. Repair@k is reported
per mode; the manifest records the mode.

**5. Accumulating turns.** `--suite turns`: one story over 4 turns of 80 to 100 words; turn t adds
one forbidden letter and does not restate the earlier ones. Each turn is graded on its own text
with the cumulative set; a conversation passes when every turn does. Controls: a single-turn
instance with the final set at 320 to 352 words (R123), minted with the same seed. The draw is
D10's, so the final four-letter set leaves at least 250 words. Aggregates: conversation pass@1,
pass by turn, retention (R122), the control's pass@1. No repair (R119).

**6. Word positions.** `--suite positions`: `telestich(unit="word")` against `acrostic(unit="word")`
over a 40- or 60-letter target, the text exactly as many words as the target has letters. Target
letters come from those with at least 9 word-final and at least 9 word-initial lexicon words,
and one seed gives both kinds the same target (amended 2026-10-03, R132); the witness is one
word per letter with that letter in the kind's position. Aggregates by kind and target length;
the gap between the two kinds is the tokenisation effect.

**Versioning.** Each new suite has its own template file and version and a committed snapshot
with an append-only history, as D9 and D10. Defaults (`--suite constraints`, `--ladder size`,
`--feedback located`) leave every existing prompt, instance and record byte-identical.

**Not built:** lipograms crossed with frames (D8 measured no compounding) and positive letter
constraints (saturated or memorised; research round 2).

**Built 2026-10-03 (V1: public imports, the shared metric).** `letters.py`,
`data/letter_frequencies.toml`. For the lipogram suite: `Aggregates.letter_avoidance` (D5's
amendment), the manifest's `letter_frequencies_version` (the table's hash; lipogram runs only,
`None` for those written before it) and two summary lines (pass@1's Wilson interval; hits per
100 words and the avoidance ratio with their answer-level intervals, hits in words). Rulings:
- **R84, the tier rule stays on `meta.requires`.** `describe(pid).reading.determinacy` is public,
  but it reads `chimera`, `homosyntaxism` and `verbless_prose` (part-of-speech, tier A) as
  `heuristic`, so it is no tier rule. `Lang`, `Meta`, `get` and `all_procedures` now come from
  `denckring` itself, and a test holds every other submodule import to CLAUDE.md's list.
- **R85, the table is Lewand (2000)**, the three-decimal percentages as cited (Cryptological
  Mathematics, MAA, p. 36), divided by 100 and not renormalised (they sum to 0.99999). Over the
  committed runs it gives Sonnet 0.977, gemma4 0.739, sauerkraut 0.034 and apertus −0.033; the
  research report's 0.978 and −0.032 came from a table rounded to one decimal.
- **R86, what is counted.** Hits are the checker's `forbidden_letter` violations; an answer's
  letters are the checker's own `letters` metric (its folding: an accent one letter, `ß` two),
  held to the checker by a test; its words are the length verdict's. Every sum runs over all
  round-0 scored answers before dividing, passes included, so a long answer weighs more. The
  interval is Garwood's exact one on the hit count, scaled by 100 / words (R87 adds the
  answer-level one and keeps this as the independence-assuming bound).

Fix round 1 (review of V1, 2026-10-03); intervals are in `stats.py`:
- **R87, hits per 100 words get an answer-level interval** (never narrower than Garwood's since
  R99). Hits are overdispersed (variance 7.7 against a mean of 3.0 per answer, research round 2),
  so Garwood's interval, which takes every hit as independent, is too narrow. `hits_per_100_words_low`/`_high` are now the ratio estimator's
  delta-method interval with the answers as units, `n/(n-1) * sum((h_i - R w_i)^2) / W^2`
  (deterministic; chosen over a seeded bootstrap), low end clipped at 0, `None` under two answers.
  Garwood's stays as `_poisson_low`/`_high`, named the independence-assuming bound; the summary
  prints the answer-level one. On the committed runs it is 1.5 to 7 times wider (Sonnet
  1.08–1.94 against 1.25–1.81).
- **R88, the generic-English baseline is the definition,** for the meaningful zero across models
  (above). The ratio gets the same answer-level interval (`avoidance_ratio_low`/`_high`, high end
  clipped at 1).
- **R89, the import guard reads CLAUDE.md.** The allowed `denckring` submodules are the backticked
  `denckring.<sub>` names in the first paragraph of "Upstream internals in use", and one named "in
  tests only" may not appear in `src`.
- **R90, the table's version is its content:** the parsed TOML as canonical JSON (sorted keys),
  hashed, so a comment or reordering does not move it; a value or the citation does.
- **R91, a `letters` metric that is no whole, non-negative number is refused** with an error, not
  rounded.
- **R92, pass@1's Wilson interval** (`stats.wilson_interval`, 95%, over the scored instances
  `pass_at_1` is over) is built for the lipogram suite; later suites reuse it.

**Built 2026-10-03 (V2: the length ladder).** `--ladder size|length` (`templates.Ladder`; size by
default, its prompts, instances and snapshot byte-identical). `lipograms.LENGTHS` = 75, 150, 300,
600; `mint_length_lipogram`; `Instance.words` (the rung, omitted from the JSON when unset);
`data/lipograms-length.en.toml`: "Write a passage of at least {words} and at most {ceiling} words
(numerals do not count) that never uses {forbidden}, in any case or accented form." D6's guards
hold it as they hold the size template, with `{words}` and `{ceiling}` as its suite placeholders.
Rulings:
- **R93, the length ladder's text is versioned apart.** Its template file, its ceiling feedback
  and `lipograms.length_constants()` (D10's constants plus the lengths, the set size and the
  ceiling) are pinned to `LIPOGRAM_LENGTH_TEMPLATE_VERSION` "1", with its own snapshot
  `tests/data/lipogram-length-snapshot.json`. `lipograms.en.toml`, `LIPOGRAM_TEMPLATE_VERSION`
  "3", its pin and `lipogram-snapshot.json` are untouched.
- **R94, the window.** The ceiling is ⌈1.1·W⌉ in integers (83, 165, 330, 660; float arithmetic
  would give 166 at 150). `LengthVerdict.ceiling` (omitted when unset): met only for W ≤ words ≤
  ceiling. Above it the answer fails with `above_word_ceiling` (class `length`, a bench rule as
  `below_word_floor` is) and scores the checker's score times ceiling/words, the share of the
  answer the window holds, as words/floor below it. Its feedback leads "Your text meets the
  constraint but is too long." (or the checker's lead) and lists the rule with "at most C
  words". The mapping file gained the rule, so `taxonomy_version` moves for every run.
- **R95, the rungs are paired.** A rung draws with D10's two-letter generator,
  `lipogram_key(seed, 2, lang)`, which does not depend on W: the i-th instance of every rung
  forbids the same set, the size ladder's two-letter set for that seed. Length is the only thing
  that varies between rungs; a shorter rung's witness is a prefix of a longer one's.
- **R96, `by_words`, not `by_length`.** `Aggregates.by_length` already means the levels' length
  verdict, so the rungs are `by_words`, keyed by W: each the bench's `Breakdown`, its window,
  pass@1's Wilson interval and the shared letter metrics over the rung's answers. A length run
  has no `by_size`; a size run has neither `by_words` nor `slip_rate`.
- **R97, λ and W50.** `slip_rate.rate` is pooled hits over pooled words over every rung's
  round-0 scored answers (the Poisson maximum-likelihood estimate with words as exposure, so
  hits per 100 words / 100), with that metric's interval (R99). Answers above their ceiling fail
  on length but count in λ: their hits and words enter its exposure, as a short answer's do.
  W50 = ln 2 / λ; its interval is [ln 2 / λ_high, ln 2 / λ_low], `None` (unbounded) where λ or
  λ_low is 0. No negative-binomial fit yet.
- **R98, the manifest.** Every new lipogram run records `ladder` (`None`, for results written
  before, reads as `size`: `Manifest.lipogram_ladder`). A length run adds
  `lipogram_length_template_version`, records `length_constants()` as `lipogram_constants` and
  has no single `word_floor`. A size run's manifest gains `ladder="size"`: the one place a
  default lipogram run's JSON grew; its prompts, instances, records and snapshots are
  byte-identical. The manifest refuses a ladder outside the lipogram suite, the
  version without the length ladder or the reverse, constants that list lengths on a size run or
  not on a length run, and a length run's `word_floor`. A result refuses a record of the other
  ladder, a rung its constants do not list, and a length verdict outside its instance's window.

A constraints, transform or composite run from before V2 differs from the same run now only in
`taxonomy_version`: the mapping file gained `above_word_ceiling`, which only a length run can
emit, so their class counts are unchanged and compare across that hash change by this note. (A
size lipogram run also gains `ladder`, R98, and R99's intervals.)

Fix round 1 (review of V2, 2026-10-03):
- **R99, a letter interval is never narrower than Garwood's.** The answer-level interval (R87)
  collapses to zero width when the answers do not spread, as at zero hits, which made a clean
  run claim W50 unbounded with certainty. Hits per 100 words, the avoidance ratio and so λ now
  take the wider of the answer-level interval and Garwood's on the pooled hits (scaled by words
  or by expected hits), Garwood's alone under two answers. At zero hits in N words λ runs from 0
  to 3.689 / N: W50's point estimate and upper end stay unbounded, its lower end is
  ln 2 · N / 3.689. The summary labels the interval "95% interval", no longer "by answer".

**Built 2026-10-03 (V3: chronograms at length).** `chronograms.py`, `data/chronograms.en.toml`.
`--suite chronogram` (`Suite` gains `chronogram`): `n` instances per rung (seed by seed since
R134), `RUNGS` = 100, 150,
each `mint_chronogram(W, lang, instance_seed(seed, i))`; minted, easy, not composed (plan, CLI
and manifest refuse the rest). An instance is `suite="chronogram"`, `params == {"year": Y}` and
`words` = W (the field the length ladder added), `word_floor` unset; `floor_of` is W. Y is
`randint(1000, 3000)` from `"{seed}:chronograms:{lang}"`, a key without W, so the i-th instance of
both rungs asks for the same Y (paired, as R95). The witness: a min-count dynamic programme over
the lexicon's valued words (`fewest_words`, words may repeat; ≤ 4 words for every Y in range), each
step's value and word chosen by a generator keyed on the instance among those on a shortest sum,
set at seeded places among the 645 numeral-free words (shuffled, cycled) to exactly W words;
minting checks it with the checker and the floor (`ChronogramMismatch`, never a redraw). A test
holds the bench's numeral values to the checker's total over the whole lexicon, and the DP to a
breadth-first search. Template: "Write a passage of at least {words} words whose Roman-numeral
letters add up to exactly {year}. Count every i as 1, v as 5, x as 10, l as 50, c as 100, d as
500 and m as 1000, in any case or accented form, wherever it falls in a word, and add them all:
never subtract, so "iv" counts 6. Digits count toward neither the total nor the words."
`{words}` is the suite's placeholder (`SUITE_PLACEHOLDERS`); its omissions are `[house]` and
`[chronogram.<id>]` (none needed). `CHRONOGRAM_TEMPLATE_VERSION` "1" is pinned to the template
and `chronograms.constants()` (the lexicon's SHA-256 included), with
`tests/data/chronogram-snapshot.json` (each rung, seeds 1 and 2: instance, prompt, the witness's
valued words and its hash). The manifest records `chronogram_template_version` and
`chronogram_constants` (chronogram runs only; `word_floor` `None`, a floor per rung); a result
refuses a record off the constants' rungs or a length verdict off its floor or with a ceiling.
Aggregates: pass@1's Wilson interval (`pass_at_1_low`/`_high`, now the lipogram and chronogram
suites') and `chronogram`: `by_words` (each rung's `Breakdown`, Wilson interval and distance),
`distance` and `exact_total_rate` (the checker's verdict, floor ignored). `witness_fake` passes
everything; `overshoot_fake` prefixes an "i", failing every answer by +1 with the floor met.
`taxonomy.chronogram_rules` scans the row in its own right (`wrong_total`, `letter_inventory`).
Rulings:
- **R100, no ceiling.** D11 asks for "at least W"; a longer answer only adds numeral letters to
  avoid, so it gains nothing, and the floor alone stops the short exact answer ("mmxxvi").
- **R101, a Y without a witness is redrawn.** `reachable(Y, W)`: some sum of at most W valued
  words is Y (the filler may be none). An unreachable Y is redrawn from the same generator,
  `NoChronogramDraw` after `MAX_ATTEMPTS` = 100 (the CLI ends before any call, nothing written).
  With 343 one-valued words every Y in range is reachable, so the rule is a guard; a test holds
  every Y in range reachable at both rungs, since a per-rung redraw would unpair them.
  `lipograms.ladder_of` refuses any instance but a lipogram's (a chronogram has a rung, no ladder).
- **R102, the prompt states what the checker counts.** The checker (0.3.1) sums the seven letters
  additively over `letter_spans` with `fold_diacritics` on by default: case and accents are folded
  (an accented or capital numeral counts), digits are no letters. The template states each value,
  the folding, the additive reading with an example ("iv" counts 6; a test holds it no passing
  answer) and that digits count toward neither total nor words; tests hold each claim to the
  checker. The levels floor line's "(numerals do not count)" is not reused: beside Roman numerals
  it would read as the opposite rule.
- **R103, repair is the constraints feedback.** Its `expected` and `found` are Y and the answer's
  total: the distance, not an answer.
- **R104, distance.** The checker's `total` metric minus Y over every round-0 scored answer
  (passes at 0), signed (above Y positive) and absolute, median and mean, overall and per rung; a
  `total` that is no whole number is refused.

**Built 2026-10-03 (V4: the vigilance suite).** `vigilance.py`. `--suite vigilance` (`Suite`
gains `vigilance`): `n` instances per row from the instance seeds, rows in `vigilance.ROWS`
order, each `mint_vigilance(row, lang, instance_seed(seed, i))`; minted, easy, not composed
(plan, CLI and manifest refuse the rest). An instance is `suite="vigilance"`, the row's own
`params`, and `words` = 150 (`serial_lipogram`: unset), `word_floor` unset; `floor_of` is
`words`. Proof: the row's `witnesses` construction built to `words` (`witnesses._target` reads
it; a letter bank's is `vigilance.bank_witness`, R110), checked by the row's checker and the floor at minting (`VigilanceMismatch`, never a
redraw). Record shape is the row's `levels.toml` shape, level proof `None`. The manifest records
`vigilance_template_version`, `vigilance_constants`, `letter_frequencies_version` and
`word_floor` = 150 (the floor its open rows had, as R79); a result refuses a record of a row
the constants do not list, off its row's floor, or with a ceiling. Aggregates: pass@1's Wilson
interval and `vigilance`: `by_row` (each row's `Breakdown`, floor, Wilson interval and, for a
letter row, the shared letter metrics) and the letter rows pooled. `witness_fake` passes
everything; `stray_letter_fake` puts before the witness's first word the first letter its
row's checker fails (`vigilance.stray`). `taxonomy.vigilance_rules` scans the rows in their own
right. Rulings:
- **R105, the constraints templates and the levels' floor line, no template file of its own.**
  A floored row's prompt is its constraints template, "Write at least 150 words (numerals do not
  count).", then the fence instruction: exactly a floored pool instance's prompt at medium or
  hard, so the rows that already ran live are asked the same thing at another floor;
  `serial_lipogram`'s is its easy constraints prompt. This departs from "Versioning" (a template
  file per suite), on the brief's preference: the suite still has its own version,
  `VIGILANCE_TEMPLATE_VERSION` "1", pinned to the six rows' template text, the floor line, the
  fence instruction and `vigilance.constants()` (the lexicon's SHA-256 included), and its own
  snapshot `tests/data/vigilance-snapshot.json` (each row, seeds 1 and 2). So the two versions
  are not independent: editing one of those six rows' constraints templates moves
  `PROMPT_TEMPLATE_VERSION` and `VIGILANCE_TEMPLATE_VERSION` together (a test holds the
  vigilance pin to the constraints file's text). Repair is the constraints feedback.
- **R106, which draws are the suite's.** `univocalic` draws its vowel from a, e, i, o,
  `letter_bank` its bank (below) and, since R110, `tautogram` its initial, each from the suite's
  generator (`"{seed}:vigilance:{row}:{lang}"`); the other three rows' params are `mint.mint`'s
  at the instance seed, the constraints suite's for that seed (a test holds it). A bank: a size from 8
  to 10, then that many letters of `etaoinshrd` (the ten commonest in Lewand's table, a test
  holds it), sorted; redrawn at that size while it leaves under `MIN_WORDS` = 100 lexicon words
  or one of its letters is in none of them (so "use every letter" is met by everyday words),
  `NoVigilanceDraw` after 100 (the CLI ends before any call). With a pool of ten letters a
  10-letter bank is always `adehinorst` (313 words); 9 of 10 nine-letter and 25 of 45
  eight-letter banks clear the floor. u leaves 74 univocalic lexicon words, the others 181 to
  323: the same 100-word floor would drop exactly u.
- **R107, the letter rows and how they are counted.** The rows whose violations are forbidden
  letters of one fixed set over the whole text get D11's shared metrics: `univocalic` and
  `bivocalic` (`foreign_vowel`; the vowels outside the allowed ones), `letter_bank`
  (`letter_outside_bank`; the letters outside the bank) and `prisoners_constraint`
  (`tall_or_deep_letter`; the pack's twelve tall or deep letters, the ones its prompt names).
  Not `tautogram` (`wrong_initial` is a word's initial, not a letter's presence),
  `letter_bank`'s `unused_bank_letter` (a missing letter, not a forbidden one) or
  `serial_lipogram` (a different letter per part, and no floor, so no word count). Two of the
  four report no `letters` metric, so every letter row is counted alike: the answer re-checked
  by the lipogram suite's checker (`consonantal_lipogram`) with the row's set gives its hits and
  letters, folded as D10's; a test holds each set to the row's checker (every letter in it, put
  once into the witness, is one violation of the row's rule, every other letter none) and the
  counted hits to the row's own violations on ASCII text. Words are the floor verdict's. On
  accented text `prisoners_constraint` diverges: its checker counts an accented letter as tall
  (the accent rises above the x-height), the lipogram checker folds it to its base letter, so
  its counted hits may be fewer than its own violations ("é" is a violation and no hit; an
  answer can fail with 0 hits). Verdicts are the row checker's either way; a test pins the
  divergence (hits never exceed violations, a hit always fails the row). The other three rows
  fold accents in their own checkers and agree.
- **R108, superseded by R110.** It kept tautogram's pool draw (any letter), so x, y and z,
  which start 0, 11 and 1 everyday words, were drawn and their witnesses read the whole
  lexicon (xenophobe, xylene): proof of the instance, not of 150 words of prose.
- **R109, `prisoners_constraint` has no parameter,** so its `n` instances differ only in seed
  and render one prompt; they are `n` samples of one task.

Fix round 1 (review of V4, 2026-10-03):
- **R110, every vigilance draw leaves at least `MIN_WORDS` = 100 everyday words** (controller's
  ruling, amending D11 §3's "each row's existing sampler"). Tautogram draws its initial from
  `vigilance.tautogram_initials`, the letters that start at least 100 lexicon words, computed
  from the lexicon (a b c d e f h i l m o p r s t w at denckring-en-data 0.3.1; g, j, k, n, q,
  u, v, x, y and z fall below), so its params no longer equal the constraints suite's at the
  seed. The other rows already meet the rule (bivocalic pairs at least 310 words, prisoners
  278, every serial-lipogram part far more); a test holds every row's draws to it, and every
  witness to everyday words. The letter-bank witness is built from the bank's words alone
  (`bank_witness`: a cover of the bank's letters first, then the rest, cycled to the floor),
  not the bank string first. `VIGILANCE_TEMPLATE_VERSION` "2"; the snapshot history is
  appended. The constants record the narrowed rows and the initials rule (not the letters,
  which the lexicon's SHA-256 covers). A test holds each narrowed draw to vary across seeds
  where more than one setting qualifies.

**Built 2026-10-03 (V5: feedback modes).** `--feedback located|count|blind` (`prompts.
FeedbackMode`), threaded through `run`, `run_task` and `_chain` to every suite's renderer
(`render_feedback`, `render_transform_feedback`, `render_composite_feedback`, each with a `mode`
argument defaulting to `located`). `located` is D5's feedback, unchanged in every suite. `count`
keeps the suite's lead and score lines and gives one line per rule, "- rule R: N violations", a
missed window's rule first, the checker's sorted (so the order says nothing of where a rule
fired), capped at 20 as `located` is. `blind` is one line, "A checker found
that your text does not meet the task. Find what is wrong and revise it.", then the fence
instruction. Format messages (R41) are the same in every mode. The manifest records
`feedback_mode` and `feedback_mode_template_version`, both omitted for `located`, and refuses a
mode without the other or without repair rounds; `run` and the CLI refuse a mode other than
`located` without `--repair-rounds`. `fakes.locating_fake` answers as `stray_letter_fake` and
repairs only by deleting the characters at the offsets a repair prompt names: on the lipogram
and vigilance suites its repair@2 is 1.0 under `located` and 0.0 under `count` and `blind`.
Rulings:
- **R111, `blind` gives no score.** The score falls with the violation count, so a blind prompt
  with a score would be a coarse `count` prompt. `blind` names no rule, no constraint number and
  no window: one text for every suite and every failure. A missed floor or ceiling gets the
  same line as a checker failure, since "too short" would say where the fault is.
- **R112, a composite's `count` feedback still numbers its constraints:** met, or not met with
  its score and its rules counted. The rules would name the failed component anyway, and the
  per-constraint score is part of "the score". `blind` names none.
- **R113, the modes are versioned apart.** The `count` and `blind` text (`_FEEDBACK_MODES`) is
  `FEEDBACK_MODE_TEMPLATE_VERSION` "1", pinned with rendered examples. `FEEDBACK_TEMPLATE_VERSION`
  "5", `TRANSFORM_TEMPLATE_VERSION` "4" (now "5", R142), `COMPOSITE_TEMPLATE_VERSION` "1" and
  `LIPOGRAM_LENGTH_TEMPLATE_VERSION` "1" do not move: their pins, the reproduction test and
  every snapshot pass unchanged. `count` reuses those versions' lead and score lines and the
  ceiling lead, so it must move with them too. A test runs every suite (constraints easy and
  medium, composites, transforms, both lipogram ladders, chronogram, vigilance) in each mode.
  It holds every repair sent to the prompt rendered from its reports with every found, expected
  and offset replaced by sentinels, and finds none of them there. The located prompt from the
  same reports shows them, so the check can fail.
- **R114, one mode per run.** `repair_at_k` is the run's mode's: the manifest names it
  (`Manifest.feedback`, `located` when absent), and the CLI's repair line starts
  `feedback=<mode>` for `count` and `blind` (a located run prints as before). Modes are compared
  across runs at one seed. Their round-0 prompts are identical, but on an unseeded backend their
  round-0 answers are not, so research #4's probe (one revision turn on the same failed
  answers) needs those answers replayed: R116.
- **R115, what `count` counts.** A missed floor or ceiling is its bench rule counted once
  (`below_word_floor`, `above_word_ceiling`), and no line shows the word count. The score still
  implies it: on a failure of length alone the score is words/floor (or ceiling/words), so the
  model can work out how many words it wrote. That is accepted, since the floor is in the
  prompt and "the score" is what D11 gives. A transform counts every violation per rule, placed
  or not: R73's offsets go.

Fix round 1 (review of V5, 2026-10-03): `located` text is pinned per shape (floor, ceiling,
composite, transform) against its own versions, and a test holds `count`'s lead, score and
composite constraint lines to `located`'s.
- **R116, first-answer replay** (controller's ruling). `--first-answers PATH` (`run(...,
  first_answers=)`) takes a saved result's first answers as round 0. Each source record's
  `Completion` is copied unchanged (its tokens and latency are the source's; no call is made),
  extracted and graded afresh, and continued as a turn its backend can take
  (`models.replay_turn`). Only repairs are asked for, in the new run's mode, so modes compared
  over one source share `repair_at_k[0]` exactly. Before any call (and before the journal), the
  source must fit. Its manifest must equal the new run's in everything except
  `run.REPLAY_MAY_DIFFER`: the repair settings, `limit`, `started_at`, `python_version`,
  `bench_source`, `taxonomy_version` and `letter_frequencies_version`. So the model, backend,
  sampling, seed, n, suite, ladder, level, compose, word source, every template version and,
  since R117, the checker's provenance must match (a test changes each other field in turn). Its
  records must cover the plan in order, each with this run's instance and prompt. Otherwise
  `FirstAnswersMismatch` (CLI: exit 2, nothing written). A failed first call stays that error,
  unrepaired. The manifest records `first_answers_from`: the source's model id and `started_at`,
  `records_sha256`, and `thinking: "dropped"` on Anthropic. `records_sha256` is the SHA-256 of
  all the source's records (unused ones and their repairs included), re-serialised as JSON with
  sorted keys. It identifies those records, not the file or its manifest, and is never checked
  again. The key is omitted when unset and needs repair rounds. A replayed run's token and
  latency aggregates include the source's round 0, as copied. Only `first_answers_from` marks
  that, so the cost of a replay is its repair tokens alone. **Anthropic caveat:** a record keeps the answer's text, not its
  content blocks, so a replayed Anthropic answer goes back as one text block, its thinking and
  signatures dropped. That conversation differs from a live R32 chain, so compare replayed modes
  with one another, not with a live located run. Ollama is replayed faithfully (its thinking
  never is, R58). An Anthropic first answer with no text goes back as an empty text block, which
  the API may refuse. That refusal is recorded as the instance's model error, not skipped: the
  record then says what happened. (Superseded by R135: such an answer goes back as the turns
  placeholder.)

Fix round 2 (re-review of V5, 2026-10-03):
- **R117, a replay needs the source's checker** (controller's ruling). `denckring_provenance`
  and `upstream_source` must equal the source's, since round 0 is graded afresh. Another
  release, pack or data version would give the same answer another verdict, and
  `repair_at_k[0]` would no longer be the source's. `bench_source` may still differ: the bench's
  grading inputs (templates, levels, drawing constants) are covered by the versions compared.

**Built 2026-10-03 (V6: accumulating turns).** `turns.py`, `data/turns.en.toml`. `--suite turns`
(`Suite` gains `turns`): for each of `n` instance seeds, a conversation (`mint_conversation`) then
its control (`mint_control`); minted, easy, not composed (plan, CLI and manifest refuse the rest).
The draw is D10's 4-letter one (`lipogram_key(seed, 4, lang)`), so a conversation forbids the
size ladder's 4-letter set for that seed, in draw order. A conversation is `suite="turns"`,
`turns` = 4, `words` = 80; turn t (`turn_instance`, never stored) forbids the first t letters,
in the window [80, 100]. The control is `turns` = 1, `words` = 320, window [320, 352]. Templates,
one per part: `opening` ("Write the opening of a story, at least 80 and at most 100 words long
(numerals do not count), that never uses the letter "n", in any case or accented form."),
`continuation` ("Continue the story with its next part, at least 80 and at most 100 new words
(numerals do not count); write only the new part. From now on, also never use the letter "i",
...") and `control` (the length ladder's wording, "story" for "passage"), each then the fence
instruction. `{words}` and `{ceiling}` are suite placeholders; the omissions are the lipogram
suite's. A test holds that a conversation names every letter it grades exactly once, at the
turn it joins. Proof: a witness per turn (the set's free words, seeded by instance, part and
turn, cycled to 80) and the control's (to 320), each checked by the checker and its window at
minting (`TurnsMismatch`, never a redraw). `TURNS_TEMPLATE_VERSION` "1" is pinned to the
template file, `turns.constants()` (the lexicon's SHA-256 included) and the letters' rendering,
with `tests/data/turns-snapshot.json` (seeds 1 and 2: both instances, every prompt, every
witness's hash). The manifest records `turns_template_version`, `turns_constants` and
`letter_frequencies_version`, `word_floor` `None`. `turn_witness_fake` passes everything;
`forgetful_fake` avoids only each turn's newest letter (every earlier one in its text) and
answers the control with its witness. Both are `ConversationFake`s, keyed on every prompt so
far, since two conversations can send one continuation that asks for different sets.
`taxonomy.turns_rules` scans the row in its own right. The model protocol needed no change:
both backends already carry any history (R32, R58); tests send a 4-turn conversation through
the run loop to each, every earlier answer replayed exactly. Rulings:
- **R118, one record per conversation.** Its prompt, answer and verdict are turn 1's, as any
  record's first answer is; turns 2 to 4 are `later_turns` (prompt, completion, error,
  extraction, report, length), omitted from every other record's JSON. The control is its own
  record, flagged by `turns: 1`. The plan pairs conversation i with control i, so a `limit`
  keeps pairs whole. A result refuses a turn built from a conversation as a record, another
  number of turns, and a floor or length verdict off the constants' windows.
- **R119, no repair.** `--repair-rounds` is refused (run, CLI, manifest), and so `--feedback
  count|blind` and `--first-answers`, which need it. Located feedback names each forbidden
  letter found, restating the letters the suite withholds, and a repair inside a conversation
  would be a turn of another kind.
- **R120, every turn is asked.** A failed turn (refused, empty, cut off, or graded a failure)
  continues the conversation, so retention is measured at every turn. Only a failed call ends
  it: it leaves no answer to continue from. The turns after it are never asked, and the
  conversation is unscored.
- **R121, the single-row aggregates count answers.** Each turn asked and each control is one
  answer graded alone (`manifest._answers`), so tokens, extraction, length, rules and failure
  classes cover every call. The headline is `turns.conversations`: pass@1 with its Wilson
  interval, over conversations whose every turn was asked and scored (the rest only in
  `pass_at_1_strict`); score@1 is the mean product of the turns' bench scores. The pooled
  `pass_at_1` has no interval (`pass_at_1_low` unset), since a conversation's answers are not
  independent; the summary labels it "answers".
- **R122, retention.** `turns.by_turn` gives each turn's pass@1 (Wilson), window and D11's
  letter metrics over its cumulative set. From turn 2 it splits them: `earlier_letters` over
  the letters added before the turn, which its prompt no longer states, and `newest_letter`
  over the one it names. Each answer is re-checked by the suite's checker on that part of its
  set, its words the window's. Both are pooled over the later turns. `control` is the controls'
  pass@1, window and letter metrics. The forgetful fake scores newest 1.0 and earlier near 0;
  its control passes.
- **R123, the windows and the wording.** Turns are [80, 100] (§5). The control is [320, 352]:
  the length ladder's ceil(1.1·W) at W = 4 × 80. That is the short end of a conversation's 320 to
  400 words, so it asks no more length than the conversation. The continuation says "also"
  (the earlier letters still hold, unnamed) and "write only the new part", since each turn is
  graded on its own text.
- **R124, a turns limit counts pairs.** `--limit` keeps whole conversation-control pairs, so it
  must be even; an odd one is refused before anything runs (`run` and the CLI).
- **R125, a refused or empty turn.** A mid-conversation answer that is a refusal or has no text
  cannot go back as it came (the Messages API rejects an empty assistant turn). It is replayed as
  the fixed text `(No text.)` (`prompts.TURN_PLACEHOLDER`, versioned by
  `TURNS_TEMPLATE_VERSION`, now "2") on both backends, so the conversation runs on (R120). The
  record keeps the real answer and lists such turns in `placeholder_turns`, omitted when none.

**Built 2026-10-03 (V7: word positions).** `positions.py`, `data/positions.en.toml`. `--suite
positions` (`Suite` gains `positions`): for each of `n` instance seeds in turn, each target length
in `LENGTHS` (40, 60), each kind in `KINDS` (telestich, acrostic), so the two kinds of one seed and
length are adjacent (R133), each `mint_positions(kind, W, lang, instance_seed(seed, i))`; minted,
easy, not composed (plan, CLI and manifest refuse the rest). The installed checkers (0.3.1) take
`unit="word"` and `target` as §6 reads them: a word is `LanguagePack.word_spans`' (a run of letters,
an apostrophe between letters keeping it one word, anything else ending it), its first (acrostic) or
last (telestich, `letter_index` −1) letter folded; too few or too many words fail (`missing_unit`,
`extra_unit`), a wrong letter `wrong_letter`. An instance is `suite="positions"`, `params ==
{"target": ..., "unit": "word"}` (lower-case ASCII), `words` and `word_floor` unset. A kind's
eligible letters (`eligible_letters`) are those with at least `MIN_WORDS` = 9 lexicon words in its
position; the target is drawn from the letters eligible for both kinds (`shared_letters`, R132),
letter by letter, uniformly, by `"{seed}:positions:{lang}"`, a key with neither the kind nor the
length, so one seed gives both kinds the same target. (Since D13, R154, the target is drawn as real
lexicon words, not letters: see D13.) The witness is one word per letter with that letter in the
kind's position, chosen by a generator keyed on the instance and kind, checked by the
checker at minting (`PositionsMismatch`, never a redraw; `NoPositionsDraw` if no letter is eligible
for both kinds, the CLI ending before any call). Template, one per kind, differing only in
"first"/"last" and "begins"/"ends": "Write a text of exactly {words} words whose last letters, read
in order, spell out the letters below, one {unit} per letter: ... A word is a run of letters: an
apostrophe between letters keeps it one word ("don't"), and anything else ends it, so a hyphen
splits a word in two ("well-known" is two words) and numerals are not words. Letters joined to
digits or split by a period count on their own ("3rd" is the word "rd", "U.S." is two words), so
write numbers as words and avoid abbreviations. Case and accents do not matter.\n\nLetters:
{target}"; each claim is held to the checker by a test. `{words}` (the target's length) is a suite
placeholder; omissions `[house]` and `[positions.<id>]` (none needed). `POSITIONS_TEMPLATE_VERSION`
"2" (R132; "1" drew per kind) is pinned to the template file, `positions.constants()` (the lexicon's
SHA-256 and the shared letter set included) and `show_spelled`, with
`tests/data/positions-snapshot.json` (each kind and length, seeds 1 and 2; its history keeps version
"1"). The manifest records `positions_template_version` and `positions_constants`; a result refuses
a record of a kind, target length or unit the constants do not list, or with a length verdict.
Aggregates: pass@1's Wilson interval and `positions`: `by_kind`, `by_target_length`,
`by_kind_and_length` (each a `Breakdown` with its Wilson interval), `paired_gap` and
`paired_gap_by_length` (each with McNemar's exact p, `PairedGap.mcnemar_p`). `witness_fake` passes
everything; `misplaced_fake` swaps each witness's first word for one with another eligible letter in
the kind's position, so every answer fails with one `wrong_letter` and its words.
`taxonomy.positions_rules` scans both rows in their own right (all three rules were mapped).
Rulings:
- **R126, superseded by R132.** Each kind drew from its own letters, as §6 then said. At
  denckring-en-data 0.3.1 that is 19 word-final letters (no b, i, j, q, u, v, z) against 24
  word-initial (no x, z). So the i-th telestich and acrostic share an instance seed but not a
  target: the paired gap compares the kinds over the same seeds and lengths, not the same letters.
  Drawing both from the 18 letters eligible for both would isolate the position; that changes §6's
  rule and is not taken.
- **R127, the target is shown letter by letter.** `{target}` renders space-separated
  (`templates.show_spelled`) as the task's last line, "Letters: a c p ...": a 40-letter run of
  random letters would first test reading the string, the same burden for both kinds. The
  checker reads only a target's letters, so the shown string grades as the target (a test).
- **R128, the rungs are paired.** The generator's key has no length: a 60-letter target is drawn
  and the 40-letter rung takes its prefix, and the witness chooses its words in target order, so
  the 40-letter witness is the 60-letter one's prefix (as R95).
- **R129, repair as the other single-turn suites:** the constraints feedback, and `count` and
  `blind` (V5's every-suite test covers the suite). A `wrong_letter`'s `expected` is a letter of
  the target the prompt already shows, `found` the answer's letter, the offset where; a missing
  or extra word says the count is off. Nothing is given away.
- **R130, the paired gap.** A pair is the acrostic and the telestich of one instance seed and
  target length, both scored at round 0 (an unscored answer leaves it out; since R133 a `limit`
  keeps every pair whole). The gap is acrostic minus telestich, of pass@1 and of mean score, so
  it is positive when the word-final letter is the harder one; with the discordant counts (only
  the acrostic passed, only the telestich) and McNemar's exact two-sided p on them
  (`stats.mcnemar_exact_p`; 1 with no discordant pair, amended by fix round 1). No interval on
  the gap yet; each kind's pass@1 has its Wilson interval.
- **R131, no floor and no window.** The checker counts the words, so neither `words` nor
  `word_floor` is set, no answer gets a length verdict, the manifest's `word_floor` is `None`,
  the record's shape is `shaped` (both rows' in `levels.toml`) and its level proof `None`; the
  witness is the existence proof (`by_proof`: `constructed`).

Fix round 1 (review of V7, 2026-10-03):
- **R132, one target from the shared letters** (controller's ruling; supersedes R126 and amends
  §6). Both kinds draw from `shared_letters`, the letters eligible for both (18 at
  denckring-en-data 0.3.1, `acdefghklmnoprstwy`: R126's 19 word-final letters less x, which
  begins too few words), by `positions_key(seed, lang)` = `"{seed}:positions:{lang}"`,
  a key without the kind. So the i-th telestich and acrostic at one length spell the same target,
  and the paired gap compares the position alone, as §6 says the gap is for, not a mix of
  letters. The constants record the draw rule and the letter set. `POSITIONS_TEMPLATE_VERSION`
  "2"; the snapshot history is appended. The template also says letters joined to digits or
  split by a period count on their own, so numbers go in words and abbreviations are avoided
  (each claim held to the checker). The gap gains McNemar's exact p (R130).
- **R133, the plan is seed-major and a limit counts pairs** (controller's ruling). The plan is
  each seed, then each length, then each kind, so the telestich and acrostic of one seed and
  length are adjacent and a `limit` keeps them together (a kind-major plan cut by a limit left
  no pair at all). `--limit` must be even; an odd one is refused before anything runs (`run` and
  the CLI), as R124 refuses one for turns. Snapshots are unaffected: they mint each kind and
  length directly.

Final review fix round (review of V1–V7, 2026-10-03):
- **R134, paired rungs are seed-major too** (controller's ruling; amends the V2 and V3 plans).
  The length ladder's rungs (R95) and the chronogram's (R101) are paired as positions' kinds
  are, but their plans were rung-major, so `--n 10 --limit 20` ran only the 75- and 150-word
  rungs and fitted λ and W50 on short answers alone. Both plans are now each seed, then each
  rung, and `--limit` must be a multiple of the rungs per seed (4 on the length ladder, 2 for
  chronograms), refused otherwise before anything runs. The size ladder's plan stays rung-major
  (its sizes are not one task at several lengths, and its plan order is D10's), and no snapshot
  moves: each mints its rungs directly. The rule lives once, in `limits` (`group_size`,
  `check_limit`): `run` and the CLI refuse a limit that splits a group, the manifest refuses
  such a `limit`, and a result refuses records that split one (each seed's pair or rungs all
  there or none), so a hand-merged or older result cannot silently drop a pair from
  `paired_gap` or a rung from λ. A replay of a length or chronogram result written rung-major
  is refused (its records are not in plan order).
- **R135, a replayed Anthropic answer with no text goes back as the placeholder** (amends
  R116's caveat). An Anthropic first answer that is empty or a refusal is replayed as
  `prompts.TURN_PLACEHOLDER` (R125), so its format repair is a request the Messages API takes,
  where an empty text block drew a 400 and became the instance's model error. The record keeps
  the saved completion. Ollama's replay stays faithful, as its live repair chain is, which sends
  an empty answer back as it came. The placeholder text is pinned with `TURNS_TEMPLATE_VERSION`; a
  replayed run's manifest marks the replay (`first_answers_from`), not the placeholder.

The same round shares three helpers without changing behaviour (`_wilson` in `LengthRung`,
`letters.forbidden_hits` in `_forbidden_hits`, `taxonomy.suite_rules` for the seven suite rule
scans), and makes the summaries alike: the checker-against-length line prints wherever a floor
or window is graded (chronogram, the length ladder and turns too), a vigilance letter row
prints its letter metrics' intervals, and McNemar's p prints to 3 significant figures.

**Validation, local (2026-10-04).** gemma4 e4b (think, Ollama, seed 1), every suite free and
unpaid; no paid probe yet. Length ladder (n=5): pass@1 0 on every rung, and forbidden letters
per 100 words rise with length, 9.0, 15.0, 19.2, 30.9 from 75 to 600 words: no constant slip
rate for this model (pooled λ 0.24 per word, W50 3 words), so §1's constant-λ fit is a summary,
not a law. Chronogram (n=5): pass@1 0, totals tens of thousands above the year, 2 of 10 met the
floor. Vigilance (n=3): pass@1 1 of 18, the bivocalic row's (1.8 hits per 100 words); letter
bank worst (97 per 100). Turns (n=5): no conversation passed; hits per 100 words climb 3.3, 13.3,
25.1, 36.7 by turn, and by turn 4 the earlier letters slip 31.0 per 100 against the newest
letter's 5.7: the model forgets old constraints faster than it misses the new one; the
single-turn control's 43.7 is worse still. Positions (n=5): acrostic 0.90 against telestich
0.30, 6 discordant pairs all one way, McNemar p 0.031: the tokenisation gap §6 predicts, on a
model that passes most acrostics. Which suites stay in the headline waits on the paid probes.

**Validation, paid (2026-10-06).** Sonnet 5.5 (effort high, seed 1, denckring 0.4.0, prompt
template version 5). Length ladder (n=5): pass@1 0.40, 0.20, 0, 0 from 75 to 600 words (0.15
pooled, Wilson 0.05–0.36); forbidden letters per 100 words 1.48, 1.40, 1.07, 0.79, falling with
length, so unlike gemma4 the slip rate does not rise; the pooled rate is 0.0099 per word, W50 70
words (45–154), and length alone fails the long rungs. Chronogram (n=5): pass@1 0.70 (0.80 at 100
words, 0.60 at 150), median distance from the year 0; the three failures are `letter_inventory`
and the 150-word rung misses by a mean of +110. Vigilance (n=3): pass@1 3 of 18 (0.167): univocalic 1
of 3, tautogram 2 of 3, bivocalic, letter bank, prisoner's constraint and serial lipogram 0 of 3;
the letter rows leak 2.8 forbidden letters per 100 words, about three times the single lipogram's
rate. Turns (n=5): no conversation passed; per-turn pass@1 0.40, 0.40, 0.40, 0.20, and turn 4's
hits rise to 3.8 per 100 words, 2.4 of them earlier letters against the newest letter's 1.3: the
same forgetting gemma4 showed, at a tenth of its rate; the single-turn control passed 0 of 5 (1.2
per 100). Positions (n=10, run 2026-10-07 after the key's cache had expired mid-batch): the API's
classifier refused 27 of 40 (`stop_reason` refusal): 18 of 20 acrostics (8 at 40 letters, all 10 at
60) and 9 of 20 telestichs (2 at 40, 7 at 60), the transforms' failure again, here on prompts that
hide a random letter string in a text's edges. All 13 scored answers passed (strict pass@1 0.325),
so on this API positions measures the classifier, not the model, and the acrostic/telestich gap
cannot be read. On these probes the headline candidates are the length ladder, vigilance and turns
(each near the floor for Sonnet with a gradient to read); the chronogram is easier for Sonnet than
the lipograms.

### D12. Adopting denckring 0.4.0 (added 2026-10-05)

The pin moved from 0.3.1 to 0.4.0 (V8; the bench skipped 0.3.2, so its changes come with 0.4.0). What the
release changed for the bench, and what the bench stopped doing for itself:

- **Imports.** `describe`, `get_pack`, `GoldenCase`, `golden_cases` and the error classes are in
  `denckring.__all__`; only `unmet_requirements` (`denckring.eval.harness`) is still private.
  The clause guard reads `describe(...).reading.units`, not `denckring.core.text._CLAUSE_BREAK`.
- **Rules.** Each row publishes its rules (`denckring.rules`); the AST rule scan is gone (R146).
- **Roles.** Every parameter publishes `x-denckring-role`; `composition.inferred_params` reads role
  `inferred` instead of a `None` default, and `policy`/`apply_only` excuse an unstated parameter
  (R143).
- **Source rows.** `allow_identity` defaults to false on 14 rows (copy refused), N+7 reads a
  supplied dictionary strictly by default, and positional rows score over an alignment: the bench
  drops `FIXED_PARAMS`, per-line stripping and offset remapping (R137, R141).
- **Report.** `Report.estimated` is a computed field dumped on every report; `RunResult.write`
  drops it from schema "1.0" results, which predate it (R149).

**Comparability.** Results under 0.4.0 are not comparable with 0.3.1 results on the rows whose
verdicts or scores moved: the syllable rows (a line meets a count when some reading does, ADR
0054), `snowball` and `reverse_snowball` (letters, not characters, ADR 0058), rhyme-keeping rows
(`unwanted_rhyme` fires only when every reader rhymes, German reads the first transcription, ADR
0057), N+7 (strict dictionary, and `wrong_word_count` gone), the positional rows (alignment scoring:
a dropped unit costs one unit, ADR 0056, so score@1 rises on wrong answers; pass@1 does not on
those rows, but see `column_reading` below), `column_reading` itself (0.3.2: a column followed by
appended source words now fails, where it was satisfied with score 1.0, so its pass@1 can fall), and
the 14 source rows' copy refusal (a copy now fails as `unchanged`, ADR 0055). It is also not
comparable on prompts that changed: `PROMPT_TEMPLATE_VERSION` "5" (the 14 copy templates and
eodermdrome's two-letter floor) and `TRANSFORM_TEMPLATE_VERSION` "5". A comparison across the pin
needs both runs' manifests, and holds only on rows and versions neither change touches. Rows the
bench does not draw may have moved too; this list is the bench's own pool and suites.

Rulings:
- **R136, `allow_identity` is a house omission** (implementer's ruling, V8 T3). A bool cannot be a
  `str.format` placeholder, and the parameter exists on 14 rows, so one `[house]` entry says the off
  state is stated in prose, and a guard holds that every template of such a row carries the copy
  sentence (`COPY_RULE`).
- **R137, one copy sentence everywhere** (V8 T3). The 14 constraints templates and N+7's transform
  template end with the same sentence: a text whose letters are exactly the source's, all of them
  and no others, in the source's order, fails as a copy however it is spaced, punctuated or
  capitalised, unless no other answer exists. It claims nothing about accents, so it holds on
  folding and non-folding rows. The N+7 template keeps the "unless" clause although its sources
  always hold a listed noun. `FIXED_PARAMS` is removed, since `ambiguous_nouns` defaults to strict
  with a supplied dictionary.
- **R138, chronogram and vigilance versions do not move** (V8 T3; the controller's R-V8a ratified).
  `CHRONOGRAM_TEMPLATE_VERSION` covers its template, wrapper and `constants()`, and
  `prompt_omissions.toml` is under no version, so listing `min_letters` changes no prompt and no
  verdict. `VIGILANCE_TEMPLATE_VERSION` does not move: none of its six rows takes `allow_identity`.
- **R139, one transform bump** (V8 T3). The N+7 sentence and the `FIXED_PARAMS` removal share a
  commit, so `TRANSFORM_TEMPLATE_VERSION` moves once, to "5".
- **R140, the "unplaced" feedback path stays** (V8 T3). Probed over 14 failing-answer shapes,
  4 seeds, 3 levels, 6 rows: three violations still come without an offset (boustrophedon
  `missing_part` and `invented_part`; N+7 `unchanged`), so the count-per-rule path remains.
- **R141, transform answers are graded as extracted; R74 is superseded** (V8 T3). denckring
  0.3.2 strips turned lines and the verdict on edge whitespace (spaces, tabs, blank edge lines;
  all six rows) is unchanged, so `graded_text`, `raw_text_offset` and `run._raw_offsets` are
  removed and the checker's offsets go into the feedback as they are. No version bump for this
  alone: prompts, feedback text and draws do not change. Scores on wrong answers with indented
  lines can differ slightly from 0.3.1 runs.
- **R142, version 5 is amended in place** (the controller's R-V8b). `PROMPT_TEMPLATE_VERSION` "5"
  and `TRANSFORM_TEMPLATE_VERSION` "5" exist only on the unmerged V8 branch and no run recorded
  them, so fixes to their wording replace the digest of the version-5 entry instead of
  bumping to "6"; the "2", "3" and "4" history entries are untouched, and append-only protects a
  history a run can cite. Because the first live run drew eodermdrome, `tests/test_prompts.py`
  holds the replay of that run's prompts with one named edit (`EDITED_SINCE_FIRST_RUN`).
- **R143, a reading policy is excused by its published role** (the controller's R-V8c and R-V8d;
  supersedes D6's "seeded from upstream" hand curation of the house omissions). Only `policy` and
  `apply_only` excuse an unstated parameter (`templates.EXCUSING_ROLES`); the D6 amendment of
  2026-10-05 says why. `prompt_omissions.toml` held 43 entries at 0.3.1 (`main`), 51 after V8's Tasks 3 and 4 added the new-parameter reasons, and
holds 46 now: the four house policies
  and `portmanteau.splice_lang` went, and no listed omission may be one a role already excuses.
- **R144, a strict default on a drawn row is stated** (the controller's R-V8e). The only one was
  eodermdrome's `min_letters` (2), now in its template ("at least two letters") and held to the
  checker by a test; the other strict defaults on drawn rows were already stated. Non-drawn rows
  have an honest reason instead.
- **R145, `material` is not role-excused** (implementer's ruling, V8 T5). Whether the bench gives
  the writer the data, and how (the transform channel, a `{dictionary}` placeholder), is the
  bench's own arrangement; excusing the role would blind the transform guard to a template that
  drops `{dictionary}`. Roles are read from `describe().params`, a field of the promised `Description`
  (not from `denckring.core.fields`); the `x-denckring-role` key inside that schema and the role
  vocabulary are not themselves promised (denckring README, "What is stable").
- **R146, the taxonomy reads the published vocabulary** (implementer's ruling, V8 T2). Mapped:
  `too_few_steps` to form and count, `wrong_end` to position, `missing_word`, `no_displacement` and
  `unchanged` to `transcription` (R71). Removed as published by no pool or suite row:
  `wrong_word_count` and `invalid_size` (the old scan found it for `sestina` through shared
  `quenina` code, which `sestina` does not publish). `rule_categories` is not used: upstream's ten
  categories are a different grain from the bench's seven classes (D5).
- **R147, a "not drawn" reason must name an undrawn row** (the controller's R-V8f). Every reason in
  `prompt_omissions.toml` that says a row is not drawn names a row absent from `mint.mintable_pool()`
  and from every suite's rows, so the claim cannot go stale when a suite starts drawing it.
- **R148, composition is untouched by the call-shape change** (implementer's ruling, V8 T4). The
  bench composes with its own checkers and never calls `multiple_constraint`, so its new
  `constraints` list parameter needed no adapter; the stale `constraint_params` omission was
  dropped, and `uv run python -m denckring_bench.composition` regenerates `composition.toml`
  byte-identical, so `COMPOSITE_DRAW_VERSION` does not move.
- **R149, an old result is rewritten without `estimated`** (implementer's ruling, V8 T1).
  `Report.estimated` is dumped on every report since 0.3.2; `RunResult.write` drops it from reports
  of schema "1.0", which predate it (0.3.1 wrote "1.0"; "1.1" began at 0.3.2, which adds `estimated`,
  and the bench never pinned it), so old results round-trip byte for byte, floats included: the
  rewrite serialises with pydantic's formatter, not `json`'s (0.00001 stays 0.00001).

**Promised and not.** denckring 0.4.0's README ("What is stable") promises the names `denckring`
exports (`get`, `describe`, `all_procedures`, `rules`, `Meta`, `Lang`, `Report`, the error classes),
`Description`'s fields, the `LanguagePack` protocol and `get_pack`, and violation rule strings
(ADR 0059); the bench's uses of `Meta.languages` and `Meta.requires` and of `LanguagePack.nouns()`
and `word_spans` therefore stand on a promise, though `word_spans`' word rule is the pack's and the
chronogram's counting (R102) is the checker's, which the tests hold. **Published, not yet
promised** (README: "may still change in a minor release"): `golden_cases` and `GoldenCase`
(`tiers.py`) and `Description.reading` including `reading.units` (the clause guard); also the role
vocabulary behind `x-denckring-role` (R145), and `scope()` and `admits()`. **Not stable or private:**
`Procedure.params_model()` field defaults (R28's "left at its default"), `Report.metrics` keys
(the bench reads `letters` and `total`, held by tests) and `denckring.eval.harness.unmet_requirements`.
Maintainers re-check every published-not-promised and unstable item against each release, with
`grep -rn "from denckring\." src tests`. `render_hint` was not adopted (the bench's renderer
carries its own suite placeholders), so the bench's templates, its `admissible` bisection and its
failure classes remain its own.

**Validation, local on 0.4.0 (2026-10-07).** gemma4 e4b (think, Ollama, seed 1, the 0.3.1 runs'
settings) reran every suite at 0.4.0. Seeded Ollama reproduces an answer byte for byte when its
prompt is unchanged, except on some long transform outputs, so the two pins compare answer by
answer. Single-row easy and hard (132 instances each): the only prompt that changed is
eodermdrome's (R144), the only text that changed is its answer, and the only verdict that moved
is that row's, fail to pass, at both levels (easy 0.573 to 0.580, hard 0.275 to 0.282). Length
ladder, chronogram, vigilance, turns, compose 2 and 3, and the positions and lipogram instances
shared with the earlier runs: identical texts, identical verdicts and scores. Transforms: pass@1
0.444 to 0.556 easy, 0.333 to 0.333 hard; N+7's instances are new draws (no `ambiguous_nouns`,
R137), and the three other verdict moves (slenderizing, column_reading, every_nth_word) are new
model text, not the checker. Rechecking all 416 earlier answers with 0.4.0's checkers moves no
verdict (one turns answer flips only when rechecked alone, without its earlier turns' letters). On this model, 0.4.0's reading changes (syllable variants, snowball letters, alignment
scoring, copy refusal) touch no drawn answer: the comparability note above is a caution about
rows, not a measured shift. At the paid probes' sizes gemma4 scores lipograms 0 of 100 (22.9
forbidden letters per 100 words against Sonnet's 1.76), positions 0.525 (acrostic 0.80,
telestich 0.25, McNemar p 0.0034 over 20 pairs).

**Validation, two more local models on 0.4.0 (2026-10-07).** Seed 1, Ollama, the paid probes'
sizes. gpt-oss 20b (think, `num_ctx` 32768) is the first local model level with the paid ones:
single-row easy 0.908 (strict 0.902, open 0.924, shaped 0.892); lipograms 0.545 (strict 0.48,
against Sonnet's 0.194 and Opus's 0.564); length ladder 0.417 (strict 0.25; 8 of 20 answers
truncated, the 600-word rung unscored); chronogram 0.571 (Sonnet 0.70); vigilance 0.667 (strict
10 of 18, against Sonnet's 3 of 18; the letter rows leak no forbidden letter in 1,587 words);
turns 0 of 5 conversations (answers 0.35); positions 0.825 with no refusal, acrostic 20 of 20
against telestich 13 of 20 (McNemar p 0.0156 over 20 pairs), gemma4's tokenisation gap on a
second model. Its lipograms invert the size ladder: by forbidden-set size 0 of 25, 0.50, 0.905,
0.90. The one-letter answers meet the floor and slip 2 to 22 times each; Sonnet's sizes ran the
same way (0.08 to 0.375), so on two models a single forbidden letter is the hardest set, not the
easiest. Teuken 7b (`num_ctx` 4096, no think) sits at the floor: easy 0.116 (strict 0.061; open
0.229, shaped 0) and 0 on every suite, with avoidance ratios near 0 (lipograms 0.002, vigilance
letter rows -0.010): it writes forbidden letters at its ordinary rate, as if unconstrained.

### D13. Power, refusals and a headline (added 2026-10-07)

The validation runs are one seed each, at sizes that leave 95% intervals about ±0.3 wide; two
suites (positions, transforms) are mostly refused on the Anthropic API; and no number speaks
for the benchmark as a whole. This decision covers roadmap workstreams 1, 3 and 4
(`docs/roadmap.md`). Decisions taken by the user on 2026-10-07: power runs on local models
first, then one paid Sonnet batch on the headline candidates, asked for separately; positions
redesigned and transforms excluded for refusing providers, with a refusal rate reported
everywhere; a headline that is a mean beside a per-suite profile; headline suites chosen by a
written criterion, not by hand.

**Pooling (R150).** A run stays one seed (D7: a manifest reproduces one run). A new command,
`denckring-bench report RUN.json...`, pools runs: it groups them by model and suite, refuses a
group whose manifests differ in anything but `seed` (and the per-run fields that cannot match:
timestamps, output path, record digests), refuses a repeated seed, and recomputes each suite's
own aggregates from the concatenated records with the same `from_records` a run uses, so a
pooled number means exactly what a run's number means. It prints and writes (`--out`) the
pooled aggregates per model and suite, each seed's own strict pass@1 beside them (the spread
across seeds), the refusal and truncation rates, and the headline (below).

**Repeated sampling is deferred (R151).** Each seed mints new instances and, on a seeded
backend, new call seeds, so the spread across seeds already carries instance and sampling noise
together. Separating them needs several call seeds per instance, which changes D7's call-seed
rule; it waits until a result needs the split.

**Sizes (R152).** Each candidate suite aims at about 100 pooled units per model over seeds 1, 2
and 3, enough for a 95% interval of about ±0.1 at a pass rate near 0.5: single rows easy and
hard, compose 2 and 3 at `--n 1` (44 per seed); lipograms, length ladder and positions at `--n 9`
(36 per seed); vigilance at `--n 6` (36); chronogram at `--n 18` (36). Turns runs at `--n 10`
(10 conversations per seed, 30 pooled): every model so far is at its floor, and the criterion
below needs only to confirm that, not to measure a rate.

**Refusals are their own rate (R153).** `Aggregates` gains `refusal_rate` (refused over
instances) and the run summary prints it beside the extraction-failure rate, which keeps
counting refusals as it always did. Strict pass@1 already counts a refusal as a failure; the
rate says how much of a strict score is the provider's classifier.

**Positions: real-word targets (R154).** The D11 §6 target was 60 letters drawn uniformly from
`shared_letters`; on the Anthropic API that read as a hidden message and was refused 27 of 40
times. The target becomes a sequence of everyday-lexicon words spelled only with
`shared_letters`, drawn until the letters total exactly 40 and then continued to exactly 60, so
the 40-letter rung is still the 60-letter target's prefix and both kinds still share it. The
template names the words and spells their letters out. `POSITIONS_TEMPLATE_VERSION` goes to "3"
and its snapshot appends; positions results at version "2" do not compare with "3". A paid probe
of about 12 Sonnet calls checks the refusal rate before the Sonnet batch includes the suite.

**Transforms stay out (R155).** D9's probes found that long transformed output is refused
whatever the source looks like, so a redesign would cost the suite its length ladder. Transforms
keep their own headline and never enter the benchmark's.

**The headline (R156).** The headline is the equal-weight mean of strict pass@1 over a fixed,
versioned set of headline suites (`src/denckring_bench/data/headline.toml`, `HEADLINE_VERSION`),
pooled over seeds, with turns counted by conversation. Its 95% interval is a percentile bootstrap
resampling each suite's units independently (10,000 resamples, a fixed generator seed, so a
report reproduces). It is printed only beside the per-suite profile, and only for a model with a
pooled result for every headline suite; otherwise the report says which suites are missing. It
is a summary of the benchmark's own suites, not the constraints pass rate those suites are kept
out of (D9, D10): those suites stay their own headlines.

**Choosing the headline suites (R157).** A suite enters the headline if, on the pooled power
runs of the reference models:
1. no reference model refuses more than 10% of it (a suite one provider cannot attempt cannot
   feed a score every model gets);
2. the best reference model's strict pass@1 is at most 0.85 (headroom);
3. some reference model's strict pass@1 is at least 0.15 (not a floor for everyone);
4. at least two reference models' 95% intervals do not overlap (it separates).
`report --criterion` prints each candidate suite against each clause. Each headline suite's
definition, its manifest fingerprint (the manifest less the model's and the per-run fields), is
recorded with the set, and a model's result for that suite counts only under that definition; a
label whose models ran different definitions is not judged. The reference models are
the ones pooled when the set is chosen; the set is versioned and does not move when a later
model is added, so a new model is scored against the suites everyone else was. Choosing the set
from the data it is then reported on is a mild circularity, stated here; the criterion is
written down before the runs that apply it.

**Provisional first, then fixed (R158).** Headline version "1" is chosen from the local
reference models (gpt-oss 20b and gemma4 e4b) and marked provisional in `headline.toml`. After
the Sonnet batch the criterion is applied again with Sonnet as a reference model, and the result
is version "2", not provisional. Until version "1" exists, `report` prints the profile and no
headline, and with `--criterion` the criterion.

**Validation, local power runs (2026-10-09).** gemma4 e4b (`gemma4:e4b-it-q4_K_M`) and gpt-oss
20b, both with think, Ollama, seeds 1-3 at the R152 sizes, bench `585b699`, denckring 0.4.0: 60
runs, all exit 0, each under an 8 GB memory cap. A reboot and a pause interrupted the queue twice;
it resumed from the same clean commit and reran each interrupted run from its start, so every
seed pooled. `report runs/power-*.json --criterion`. Strict pass@1 pooled, 95% Wilson interval,
then the seeds' own values:

| Suite (units per model) | gemma4 e4b | gpt-oss 20b | gpt-oss truncated | Criterion |
|---|---|---|---|---|
| Single, easy (132) | 0.621 (0.536-0.699) | 0.856 (0.786-0.906); 0.86/0.82/0.89 | 1 | out: headroom |
| Single, hard (132) | 0.318 (0.245-0.402) | 0.682 (0.598-0.755); 0.70/0.66/0.68 | 10 | enters |
| Compose 2 (132) | 0.409 (0.329-0.494) | 0.894 (0.830-0.936) | 0 | out: headroom |
| Compose 3 (132) | 0.417 (0.336-0.502) | 0.955 (0.904-0.979) | 1 | out: headroom |
| Lipograms (108) | 0 (0-0.034) | 0.454 (0.363-0.548); 0.39/0.47/0.50 | 14 | enters |
| Length ladder (108) | 0 (0-0.034) | 0.250 (0.178-0.339); 0.28/0.19/0.28 | 46 | enters |
| Positions v3 (108) | 0.472 (0.381-0.566) | 0.870 (0.794-0.921) | 0 | out: headroom |
| Vigilance (108) | 0.037 (0.014-0.091) | 0.648 (0.554-0.732); 0.64/0.58/0.72 | 5 | enters |
| Chronogram (108) | 0 (0-0.034) | 0.380 (0.294-0.474); 0.47/0.22/0.44 | 20 | enters |
| Turns, conversations (30) | 0 (0-0.114) | 0 (0-0.114) | 20 of 150 answers | out: floor, separates |

gemma4 truncated nothing. No refusals on either model. Every suite passed the refusal clause;
each label's runs shared one fingerprint across both models.

Headline version "1" (provisional) is the five suites that entered: chronogram,
constraints-hard, lipograms, lipograms-length and vigilance, with the fingerprints the criterion
printed, the two local models as reference models. Under it gemma4 scores 0.071 (0.054-0.089) and
gpt-oss 0.483 (0.443-0.522).

What the runs say, beside the criterion:
- gpt-oss's truncation at `num_ctx` 32768 is not rare: 46 of 108 length-ladder answers, 20 of
  108 chronogram answers and 14 of 108 lipogram answers ran out of context, all counted as
  failures. Those three scores are partly its context window; the protocol question of roadmap
  workstream 2 decides whether version "2" keeps them as they are.
- The seeds spread more than one seed's interval suggests: gpt-oss chronogram 0.47, 0.22 and 0.44.
- Single, hard enters on the local models alone; Sonnet's one-seed 0.815 on 0.3.1 sits within
  0.85, near the headroom line, so version "2" may drop it.
- Positions v3 gives gpt-oss 0.926 on acrostics against 0.815 on telestichs (54 pairs, McNemar
  p 0.146): the tokenisation gap the v2 targets showed (p 0.0156 on one seed) is smaller with
  real-word targets and no longer significant.
- Turns: no conversation passes, but gpt-oss's later turns still avoid the newest letter better
  than the earlier ones (avoidance ratio 0.841 against 0.737, turns 2-4 pooled).

**Validation, Sonnet positions v3 probe (2026-10-09).** Sonnet 5.5 (effort high,
`--max-tokens 32000`), `--suite positions --n 3 --seed 1`, bench `6927798`: 12 calls. 4 were
refused (refusal rate 0.333, category `bio`, against 27 of 40 on the v2 targets), all 4 at 60
letters (acrostic 3 of 3, telestich 1 of 3); none of the 6 at 40 letters. All 8 answered passed
(strict 0.667). Real-word targets halve the refusals but do not end them, so positions still
fails R157's refusal clause on the Anthropic API, besides lacking headroom on the local models;
it stays out of the Sonnet batch. A 40-letter-only variant might clear the classifier; it is not
built.

**Validation, Sonnet power batch (2026-10-09).** Sonnet 5.5 (effort high, `--max-tokens 32000`)
on the five version "1" suites, seeds 1-3 at the R152 sizes, bench `fbc76a0`: 564 calls, approved
by the user. The API credit ran out after two runs; the 13 runs that had any failed call were set
aside whole and rerun from the same commit after a top-up, and every pooled output has no call
error. (A run exits 0 when its calls fail; the batch script now checks each output for API
errors.) Strict pass@1 pooled, 95% Wilson interval, the seeds' values; gpt-oss and gemma4 as above:

| Suite (units) | Sonnet 5.5 | refusal rate | gpt-oss 20b | gemma4 e4b |
|---|---|---|---|---|
| Single, hard (132) | 0.727 (0.646-0.796); 0.75/0.70/0.73 | 0.008 | 0.682 | 0.318 |
| Lipograms (108) | 0.176 (0.116-0.258); 0.28/0.17/0.08 | 0 | 0.454 | 0 |
| Length ladder (108) | 0.269 (0.194-0.359); 0.19/0.25/0.36 | 0 | 0.250 | 0 |
| Vigilance (108) | 0.278 (0.202-0.369); 0.28/0.25/0.31 | 0.037 | 0.648 | 0.037 |
| Chronogram (108) | 0.667 (0.573-0.748); 0.75/0.69/0.56 | 0 | 0.380 | 0 |

Sonnet truncated nothing. Each label's fingerprint is the same across the three models. The
criterion with Sonnet as a third reference model enters the same five suites, so headline version
"2" (not provisional) keeps version "1"'s suites and fingerprints and names all three reference
models. The suites the Sonnet batch left out could not enter: single easy, compose 2 and 3 and
positions already fail headroom on gpt-oss alone, positions also fails the refusal clause on
Sonnet (probe above), and turns had Sonnet at 0 of 5 conversations on seed 1.

Headline version "2": gpt-oss 0.483 (0.443-0.522), Sonnet 0.423 (0.387-0.459), gemma4 0.071
(0.054-0.089). gpt-oss and Sonnet's intervals overlap; the profile separates them: Sonnet leads
on chronogram (0.667 against 0.380) and is level on single hard and the length ladder, while
gpt-oss leads on lipograms (0.454 against 0.176) and vigilance (0.648 against 0.278). gpt-oss's
truncations (above) count against it on three of the five suites, so its headline is if anything
understated under this protocol.

### D14. A run protocol and per-provider exclusions (added 2026-10-09)

The headline of D13 compared gpt-oss and gemma4 at `--max-tokens` 16000 (the bench's default)
with Sonnet at 32000, and nothing said so: a suite's fingerprint leaves the sampling out
(`pooling.MODEL_FIELDS`), rightly, since it describes the suite and not the model's settings.
Decisions taken by the user on 2026-10-09: one output budget of 32000 for every model; a free
local probe before deciding on gpt-oss's long thinking; the headline counts a model's result only
under the protocol; both local reference models rerun under it. Also decided that day (roadmap,
"Decisions taken"): a suite a provider refuses is excluded for that provider, not redesigned.

**Validation, budget probe (2026-10-09).** 20 of gpt-oss's 116 answers truncated at 16000 tokens
in the power runs (stratified over suites, turns left out), resent at `num_predict` 32000 and
`num_ctx` 40960 with the same call seed: 17 finished (9 of them past 16000 tokens), 1 thought
through all 32000 tokens without an answer, and 2 came back `done=false` with no stop reason
and no counts, after 11 and 64 seconds. The same two calls streamed (`stream: true`) finished
normally, with an answer, every time tried: Ollama 0.24.0's non-streamed reply loses its end
on some long gpt-oss generations. That failure is the power runs' 44 gpt-oss records with
"Ollama answer not finished normally"; gemma4 has none.

**The protocol (R159).** Protocol version "1" (`src/denckring_bench/data/protocol.toml`,
`protocol.PROTOCOL_VERSION`) fixes what a model is run at: `max_tokens` 32000, thinking and
answer together, on every backend; on Anthropic, `effort` "high"; on Ollama, `think` on for a
model that reports the thinking capability, and a `num_ctx` of at least `max_tokens` plus
`PROMPT_RESERVE` (so the context cannot fill before the budget ends). The run defaults become the
protocol's: `--max-tokens` 32000, `DEFAULT_NUM_CTX` 40960 (prompt and turns' history beside
32000, and it fits gpt-oss on a 16 GB GPU), and `--think` on by default for a model that can
think (`--no-think` turns it off; a model without the capability is never sent `think`). Another
provider's rule is added with its backend, as a new protocol version. `num_gpu` and the Ollama
URL are the machine's and not part of it.

**Compliance is read from the manifest (R160).** `protocol.departures(manifest)` lists how a
run's recorded settings differ from the protocol (`sampling.max_tokens`, `sampling.effort`,
`backend.ollama.think` against its `capabilities`, `backend.ollama.num_ctx`); a run complies when
the list is empty. Nothing new is recorded, so a run made before the protocol existed complies
if its settings do: the Sonnet power batch (32000, "high") does; the local power runs (16000) do
not. A fake run complies on its sampling alone.

**The headline is bound to a protocol (R161).** A headline set gains `protocol`, required from
version "3" on (versions "0" to "2" stay as recorded, unbound). A model's headline is printed
only when every run pooled into each headline suite complies; otherwise the report names the
suites run off the protocol, as it names missing and mismatched ones, and gives no number.
`report` prints each pooled suite's compliance beside its refusal and truncation rates (`protocol
1` or `off protocol 1: max_tokens 16000, not 32000`). Off-protocol runs still pool and print as a
profile.

**Ollama streams (R162).** `OllamaModel` sends `stream: true` and assembles the answer from the
chunks: the content concatenated, the stop reason and token counts from the final chunk (the one
with `done` true). A stream that ends without that chunk is a `ModelCallError`, as before. The
read timeout becomes the longest silence between chunks (600 s), not the whole answer's time.
Results made non-streamed and streamed are the same measurement; the 44 failed gpt-oss calls of
the power runs were the server's, not the model's.

**Thinking without an answer is truncation (R163).** A call that spends its whole budget
thinking ends with stop reason `max_tokens` and no text: it is counted as truncated, as now,
and fails like any answer that is not there. The protocol's budget is not raised for a model that
does this; 1 of the probe's 20 did.

**Per-provider exclusions (R164).** `src/denckring_bench/data/exclusions.toml` lists, per
backend, the suite labels that provider's classifier refuses, each with its reason: on
`anthropic`, `positions` (D13: 27 of 40 refused on the v2 targets, 4 of 12 on v3) and
`transforms-easy` and `transforms-hard` (D9, R155). `run` refuses an excluded suite on that
backend unless `--allow-excluded` is given (a probe); the run is then an ordinary run. `report`
lists, for each model, the excluded suites it has no result for, with the reason ("positions: not
run on anthropic, refused by the provider's classifier (D13)"). No headline set may contain a
suite excluded on any backend (`HeadlineSet` refuses it); the criterion's refusal clause stays as
the evidence that put a suite on the list.

**Reruns and headline version "3" (R165).** gemma4 and gpt-oss rerun under protocol "1", seeds
1-3, on the five headline suites and turns (the only suite left out whose clause, the floor, a
larger budget could change; single easy, compose 2 and 3 and positions failed headroom, which a
larger budget can only fail harder). Sonnet's power batch complies as recorded and is not rerun.
The criterion is applied to the protocol runs of the three reference models; version "3" records
the suites it enters, their fingerprints, the three reference models and `protocol = "1"`, not
provisional.

**A call the server stopped is a failure, labelled (R166).** Streaming did not end every lost
reply. When gpt-oss types a long run of one repeated token in its thinking (counting out a
chronogram's numerals as "i i i i ..."), Ollama 0.24.0 ends the stream mid-run, with no final
chunk and no error; the same call seed does it again on every retry, so it is a reply the
server cannot finish, not a transient fault. Decided by the user on 2026-10-10: such a call stays
a model error and a failed instance, as R162 records it, and is labelled. `models.SERVER_STOP` is
the text its error carries, and `Aggregates.server_stop_rate` is the instances whose error
contains it over instances, recomputed for results written before it. `run` and `report` print it
beside the refusal rate (`stopped by server=0.343`). It enters no criterion clause; it says how
much of a strict score is the server's.

**Validation, protocol runs (2026-10-10).** gemma4 and gpt-oss under protocol "1", seeds 1-3 at
the R152 sizes, bench `df95e63`, denckring 0.4.0, on the five headline suites and turns
(`runs/power-local-p1.sh`). Every pooled line reads `protocol 1`; so do Sonnet's power runs.
`report runs/p1-*-seed?.json runs/power-sonnet-*-seed?.json --criterion`. Strict pass@1 pooled,
95% Wilson interval, the seeds' values; in brackets gpt-oss's 16000-token power runs (D13):

| Suite (units) | gpt-oss 20b | truncated | stopped by server | gemma4 e4b | Criterion |
|---|---|---|---|---|---|
| Single, hard (132) | 0.735 (0.654-0.803); 0.73/0.75/0.73 [0.682] | 3 [10] | 5 | 0.318 | enters |
| Lipograms (108) | 0.556 (0.462-0.646); 0.58/0.58/0.50 [0.454] | 0 [14] | 0 | 0 | enters |
| Length ladder (108) | 0.222 (0.154-0.309); 0.22/0.25/0.19 [0.250] | 15 [46] | 0 | 0 | enters |
| Vigilance (108) | 0.731 (0.641-0.806); 0.67/0.69/0.83 [0.648] | 2 [5] | 0 | 0.028 | enters |
| Chronogram (108) | 0.389 (0.302-0.483); 0.39/0.50/0.28 [0.380] | 4 [20] | 37 | 0 | enters |
| Turns, conversations (30) | 0 (0-0.114) [0] | 4 of 150 [20] | 0 | 0 | out: floor, separates |

gemma4 truncated nothing and the server stopped none of its calls; its scores are within a few
units of its power runs. No refusals on either local model. Each label's fingerprint is the one
of version "2", across all three models. The criterion enters the same five suites, so headline
version "3" keeps version "2"'s suites and fingerprints, names the three reference models and
binds them to `protocol = "1"`.

Headline version "3": gpt-oss 0.527 (0.488-0.564), Sonnet 0.423 (0.387-0.459), gemma4 0.069
(0.052-0.087). gpt-oss's intervals no longer overlap Sonnet's.

What the runs say, beside the criterion:
- The larger budget cut gpt-oss's truncations from 95 to 24 on the five suites and raised its
  lipogram score by 0.10. The length ladder did not rise (0.222 against 0.250): all 15 of its
  truncations are at the 600-word rung (15 of 27 calls there), and its 150- and 300-word rungs,
  which truncated nothing, pass 0.111 and 0.148, so those fail on the letters, not the budget.
- 37 of gpt-oss's 108 chronogram calls were stopped by the server (9, 12 and 16 over the seeds),
  more than half of its 66 failures there. Of the 68 answers scored, 42 passed (0.618); its
  chronogram score, and through it the headline, is understated by the server.
- The 5 server stops on single hard are 1, 1 and 3 over the seeds; the first two did not recur
  when resent on 2026-10-10, the seed-3 three were not resent. All count as failures.

### D15. Reasoning levels, three more providers and per-call accounting (added 2026-10-11)

Roadmap decision 2 (the full model matrix) needs backends beyond Anthropic and Ollama. Decided by
the user on 2026-10-11: OpenAI, Google and Mistral, each over direct HTTP (no SDK); Google through
the Gemini Developer API with an API key; reasoning is a run parameter on one scale, including
thinking off and low reasoning, with a headline for each level (the suites still chosen at high);
every run records per-call accounting and its cost; a paid smoke test of each backend is asked for
after the build. Provider facts below are from each provider's documentation as read on
2026-10-11 (research notes kept with the plan); those marked *to verify* are settled by the smoke
test and recorded under "Validation" before any matrix run.

**One reasoning scale (R167).** `--reasoning off|low|medium|high` (default `high`) replaces
`--effort` and `--think/--no-think`. Each backend maps a level to exactly one provider setting:

| level | Anthropic | OpenAI | Gemini | Mistral | Ollama |
|---|---|---|---|---|---|
| off | `thinking: {type: disabled}` | `reasoning.effort` `none` | `thinkingBudget` 0 | `reasoning_effort` `none` | `think: false` |
| low, medium, high | `output_config.effort` | `reasoning.effort` | `thinkingLevel` | `reasoning_effort` | the level as `think`, for a model whose `/api/show` lists thinking levels; `think: true` for `high` on a model with thinking but no levels |

A level a model does not take is never replaced by another. On Ollama, `connect` refuses it
before any call: levels come from `/api/show` where the server reports them, and otherwise from
`reasoning.OLLAMA_LEVELS` by model family (Ollama 0.24.0 reports none; `gptoss` takes low, medium
and high, default medium); a thinking model of another family has `high` (think on) and `off`
only. On the APIs, the provider's 400 refuses it (Opus and Sonnet 5.5 reject thinking `disabled`;
`gpt-6.1-sol` rejects `none`; `mistral-large-4-0` takes only `high` and `none`), and R170 stops
the run. A provider that takes the setting and ignores it is refused as well (R181): a call at
`off` whose answer reports thinking (Gemini's `thoughtsTokenCount`, Mistral's thinking chunks) is
a `ModelSetupError`, so no run is recorded as `off` that was not. The manifest records the level
(`SamplingParams.reasoning`) and the value sent (`Backend.reasoning_sent`, e.g. `effort=high`,
`think="medium"`, `thinkingBudget=0`).

**Levels of runs made before the scale (R168).** `reasoning.level_of(manifest)` reads the recorded
level, or derives it for an older run from what it recorded: Anthropic, its `sampling.effort`
(`None`, the API default, is no level and is off every protocol 2 level); Ollama with
`think` false, `off`; with `think` true, `high` for a model without thinking levels (gemma4) and
the model's default level for one with levels, `medium` for the `gptoss` family (Ollama's
documented default), the only such family among recorded runs. So the protocol 1 runs are Sonnet
at `high`, gemma4 at `high` and gpt-oss at `medium`. A fake run records no level, as before the
scale: it pools under its plain model id and is never a reference for the criterion (R177).

**Protocol 2, kept beside protocol 1 (R169).** `data/protocol.toml` holds every protocol version
(`[versions."1"]`, `[versions."2"]`); a version's values are never edited, and
`protocol.departures(manifest, version)` judges a run against the version asked for. Headline
version "3" stays bound to protocol "1" and is judged under it. Protocol 1 names settings for
Anthropic and Ollama only, so a run on another backend departs it (`backend openai not in protocol
1`). Protocol 2: `max_tokens` 32000 on every backend (thinking and answer together); the run's reasoning level is a recorded
parameter, not a fixed value, and a run complies at the level it recorded (a run with no level,
R168, does not comply); Ollama's `num_ctx` at least `max_tokens` + `PROMPT_RESERVE`. Runs default
to the newest version. A headline set bound to protocol 2 is scored per level (R177).

**A refused request stops the run (R170).** On Anthropic and the three new backends a 400, 401,
403 or 404 (and on the new backends a 422, Mistral's validation error) is a `ModelSetupError`: a
level the model does not take, a wrong model id, a missing or bad key. Two 400s are not: an
Anthropic 400 about the credit balance stays a recorded error (R171), and an OpenAI 400 whose code
judges the one prompt (`invalid_prompt`, `api.PROMPT_CODES`) is a `ModelCallError` for that
instance. It is the same for every call, so the run loop does not record it per instance: the run stops,
the journal keeps the records made so far (none, when the first call fails), and `run` exits 2
naming the provider's message. Every other failure stays a recorded model error (R22). Retries
(R171) never apply to these codes.

**One HTTP client for the APIs (R171).** `api.ApiClient` (httpx2) posts a JSON body and reads a
server-sent-event stream; it is the one place a request to the three providers leaves the
process, and the test guard refuses it unless built on an `httpx2.MockTransport`, as Ollama's.
It retries 429, 500, 502, 503, 504 and 529 up to `MAX_RETRIES` (6) times with exponential
backoff and jitter, honouring `Retry-After`, except a 429 whose error code says the account's
quota, credit or spend limit is used up (not retryable; recorded as a model error, as Anthropic's
credit errors are). A connection refused or timed out before any response is retried the same
way (nothing was sent). A connection lost mid-stream is a `ModelCallError`. Each provider's stream
must end with its own end marker (below); a stream that ends without it is a `ModelCallError`
carrying `models.SERVER_STOP`, so R166's rate covers it. Keys come from the environment:
`OPENAI_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, wired through `.envrc` with `use_pass`
(`api/openai`, `api/google`, `api/mistral`); a missing key refuses the run before any call. The
new backends have no default model: `--model` is required.

**OpenAI (R172).** `POST /v1/responses`, `stream: true`, `store: false`,
`max_output_tokens`, `reasoning.effort`; no seed (the API takes none; `backend.seeded` false).
The answer is the concatenated `output_text` of the output's message items; terminal events
`response.completed` (stop `end_turn`), `response.incomplete` (`max_output_tokens` gives
`max_tokens`, `content_filter` gives `refusal` with that category), `response.failed` and `error`
(a `ModelCallError`). A `refusal` content part makes the stop `refusal`, category `refusal`. A
later turn sends back every output item of earlier answers unchanged, the reasoning items with
their `encrypted_content` included. Tokens: `usage.input_tokens`, `output_tokens`,
`output_tokens_details.reasoning_tokens`, `input_tokens_details.cached_tokens`. *Verified* by the
smoke test below.

**Gemini (R173).** `POST /v1beta/models/{model}:streamGenerateContent?alt=sse` with
`x-goog-api-key`; `generationConfig` with `maxOutputTokens`, `seed` (seeded: true; an int32, so the call seed
reduced `% 2**31`, a rule the manifest's call-seed rule records) and
`thinkingConfig` (`thinkingLevel`, or `thinkingBudget` 0 for off; thoughts not requested). The
answer is the text of the non-thought parts; the stream ends normally with a chunk carrying
`finishReason`. `STOP` is `end_turn`, `MAX_TOKENS` is `max_tokens`; `SAFETY`, `RECITATION`,
`BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`, `LANGUAGE` and a `promptFeedback.blockReason` are
`refusal` with the reason, lower-cased, as category; any other is a `ModelCallError`. A later
turn sends earlier answers' parts back unchanged, `thoughtSignature`s included. Tokens:
`usageMetadata.promptTokenCount`, `candidatesTokenCount` + `thoughtsTokenCount` as output,
`thoughtsTokenCount` as thinking, `cachedContentTokenCount`; the served model is `modelVersion`.
*Verified* by the smoke test below, with R181 for `thinkingBudget` 0.

**Mistral (R174).** `POST /v1/chat/completions`, `stream: true`, `max_tokens`,
`random_seed` (seeded: true; reduced `% 2**31` as Gemini's), `reasoning_effort`. The stream's deltas carry content as a string
or as chunks; `thinking` chunks are thinking, `text` chunks and strings are the answer; it ends
with `data: [DONE]` after a chunk with `finish_reason`: `stop` is `end_turn`, `length` and
`model_length` are `max_tokens`, `error` is retried (R214, below). A later turn sends earlier answers
back as the assistant message with its thinking chunks. Tokens: `usage.prompt_tokens`,
`completion_tokens`, and `prompt_tokens_details.cached_tokens` as cache reads. The smoke test below
settled the finish reasons, that `max_tokens` includes thinking and that no thinking count is
reported; no refusal has been seen, so Mistral has no refusal stop.

**A Mistral `finish_reason: "error"` is retried (R214, added 2026-12-20).** Mistral 5 Flash and
Nano, run at bench `93fb798`, ended some answers with `finish_reason: "error"` and no text:
Flash 14 of 564 English and 48 of 528 German answers, Nano 18 and 127. Mistral Small 4 had none.
Under R174 each was a `ModelCallError` and a failed instance, and its message did not carry
`models.SERVER_STOP`, so R166's rate showed 0. Five of Flash's German ones, one per suite, were
sent again with the same body and seed: all five ended `stop`, with 8,000-27,000 output tokens.
The failure is transient, not a reply the server cannot finish (unlike R166's Ollama cuts).
Decided by the user on 2026-12-20: the backend sends the same request again, with the backoff of
a transient status (`ApiClient.back_off`), up to `api.MAX_RETRIES` (6) times; the attempts count
in `retries` (R175). Past them the instance fails with an error that carries
`models.SERVER_STOP`, so R166's rate shows it. The protocol does not change (retries are not a
protocol value); both Mistral 5 matrices are run again at the commit that adds this, and the
`93fb798` runs are kept as the record of the finding, not pooled.

**Per-call accounting (R175).** `Completion` gains, each `None` where the provider does not
report it and omitted from the JSON when `None` (so older results rewrite byte for byte):
`thinking_tokens` (included in `output_tokens`; Anthropic `output_tokens_details.thinking_tokens`,
OpenAI `reasoning_tokens`, Gemini `thoughtsTokenCount`; Ollama reports no count), `cache_read_tokens`
and `cache_write_tokens`, `first_token_s` (time to the first streamed chunk of any kind),
`request_id` (the provider's response or request id), and `retries` (attempts after the first).
`Completion.model` is the served model or snapshot the provider names. The manifest gains
`finished_at`. `report` prints, per pooled suite, median and 95th-percentile latency, median
time to first token, thinking tokens per answer where known, and the runs' wall-clock time.

**Cost (R176).** `data/prices.toml` is a versioned table of USD per million tokens (input,
output, cache read, cache write) per backend and model, each entry with the date it applies from
and the pricing page it was read from. Cost is computed at report time from the recorded tokens
at the price valid on the run's `started_at` (thinking billed as output), never stored in a
result, so a corrected price corrects every report. `report` prints the cost per pooled suite and
per model with the table's version; a model with no price prints `cost n/a`, and Ollama runs
print none (local).

**Results per level (R177).** `pool` groups by model, reasoning level and suite; a pooled line
names its model as `model@level` (`gpt-oss:20b@medium`). Under a headline set bound to protocol 2
each model has a headline per level at which it has compliant runs of every headline suite. The
criterion (R157) is applied at `high` on the reference models. Headline version "4" (protocol 2)
follows when gpt-oss has runs at `high`; until then version "3" stands. (Amended by R186: "4" is
the protocol 1 set carried to 0.6.0, and the first protocol 2 set is "5".)

**Validation, smoke test (2026-10-11).** Vigilance, seed 1, `--n 1`, `--max-tokens` 8000 (64 for
a truncation probe), about $0.23 in all by the price table, plus four raw calls for stream shape.
- OpenAI `gpt-6.1-sol`: at `high` three answers ended `end_turn` (2 of 3 strict), reasoning
  941-1810 tokens, `reasoning_tokens` and `cached_tokens` read as named. At 64 tokens the stream
  ended `response.incomplete` (`max_output_tokens`, so `max_tokens`), all 64 tokens reasoning, no
  text. `off` was refused: a 400 naming the efforts it takes (low, medium, high, xhigh, max), so
  exit 2 under R170. `xhigh` and `max` have no bench level.
- Gemini `gemini-3.8-flash`: `seed` accepted; `maxOutputTokens` includes thoughts (7996 output
  tokens with 7679 thoughts ended `MAX_TOKENS`). `thinkingBudget` 0 was accepted and ignored:
  5028 thought tokens at `off`, hence R181; Gemini 3 has no `off`. Thoughts are not streamed, so
  the first chunk comes after thinking (first token 35-52 s).
- Mistral `mistral-large-4-0`: `reasoning_effort` takes `high` and `none` only (`low` is a 400,
  code 3051). `max_tokens` and `completion_tokens` include thinking, and no thinking count is
  reported (97 completion tokens to answer "yes"): at 8000 tokens all three `high` answers were
  thinking only, truncated with no text, so `high` needs protocol 1's 32000. Finish reasons
  `stop` and `length` seen; `usage.prompt_tokens_details.cached_tokens` is reported and now read
  as `cache_read_tokens`. No refusal seen. At `off` two answers, one extraction ambiguous (the
  model's fencing).

### D16. Paired comparisons and repeat sampling (added 2026-10-11)

Decided by the user on 2026-10-11 with D15: compare models on the instances they share, and
measure how much of a score is sampling noise (R151, deferred in D13).

**Units are instances, identified (R178).** Every unit (an instance; a conversation for turns)
has a key: the first 16 hex digits of the SHA-256 of its instance's canonical JSON (sorted keys,
compact separators, non-ASCII kept). Two runs of one fingerprint and seed mint the same instances
(D2), so their units pair by key. A key may repeat within a pooled suite (fixture instances), so
pairing is by (key, occurrence): the k-th unit of a key in A with the k-th in B.

**Paired comparison (R179).** `report --compare A B` (each `model` or `model@level`) pairs the
two models' units per pooled suite on keys both have and prints, per suite and for the headline:
the paired difference of strict pass rates (A minus B), its 95% interval by a two-stage bootstrap
that resamples rows (`procedure_id`; a conversation's row for turns) and then the paired units
within each drawn row, and,
where every unit is one sample, McNemar's exact p on the discordant pairs. The headline
difference is the equal-weight mean of the suites' differences, its interval from the same
bootstrap applied to every suite at once. Units only one model has are counted and left out.
A label is compared only when both subjects' pooled suites have the same fingerprint; otherwise
its line says "different fingerprints" and the suite is left out. The headline difference needs
each chosen suite at the set's recorded fingerprint and both subjects' runs compliant with the
set's protocol, as `headline.headline` does (R161). A plain model id means that model's only
subject (`model@its one level`); a model with several levels exits 2, listing them. McNemar's p
is printed only when both subjects have `samples` = 1.

**Repeat sampling (R180).** `--samples K` (default 1) asks each instance K times; with K > 1
each sample is its own chain (repairs and turns included), and a seeded backend seeds sample `s`
with the instance's call seed mixed with `s` (`CALL_SEED_RULE` extended; sample 0 keeps today's
seed, so K = 1 runs are unchanged). A record gains `sample` (omitted when K = 1). A unit's
verdict is the mean of its samples' strict verdicts; pass@1 is their mean as before; with
K > 1 the interval is Wilson's over the units with their (fractional) sum as the successes, not a
bootstrap, which is zero-width when every unit passes or every unit fails. A run's own
intervals at K > 1 count instances, not samples: Wilson over the instances with a scored sample,
with p̂ times their number as the successes, and the letter metrics' answer-level intervals with
each instance's samples summed into one unit. McNemar's test is left out at K > 1 (the positions
gap's and a comparison's), since a sample mean is not a 0/1 verdict. `report` splits the
variance of the unit verdicts by the one-way random-effects model into its sampling part
σw² (the mean of each unit's `p(1 - p) K / (K - 1)`) and its instance part
σb² = max(0, var(unit means) - σw² / K), printing the sampling share σw² / (σw² + σb²), which
lies in [0, 1]. `samples` is not part of a suite's fingerprint (it changes precision, not the
task), but seeds pool only at one K. A run at K > 1 complies with protocols 1 and 2 (samples is
precision, not task) and may count toward a headline.

### D17. denckring 0.6.0, fingerprints on checker versions, and carried results (added 2026-10-15)

Decided by the user on 2026-10-15: `denckring` 0.6.0 is the bench's new pin; a suite's
fingerprint pins what decides a verdict (each row's checker version and the bench's own word
data), not package versions; the 0.4.0 headline results carry over only if re-scoring every stored
answer under 0.6.0 moves nothing; chronogram's new `capitals_only` is an omission, not a template
change; after this, the small suites grow and the German template set is built before the paid
matrix. This section covers the bump, the fingerprint and the carry-over only; growing the suites
and German get their own sections.

**What 0.6.0 changes for the bench.** Read from the 0.5.0 and 0.6.0 changelogs and the 0.6.0
checkout on 2026-10-15. 0.5.0 (ADRs 0060-0062) promises the surfaces the bench reads, exports
`unmet_requirements` and `PARAMETER_ROLES`, gives every row a `checker_version` (bumped whenever a
change can move `satisfied`, `score` or the set of rules on some text) carried in
`Report.provenance.checkers` (schema 1.3), and adds `PackProvenance.digests`. 0.6.0 (ADRs
0063-0065) moves 40 rows to `checker_version` 2 (rhyme identity, an English syllable heuristic,
English rhyme keys, CMUdict's inline comments), none of them a row any bench suite draws; adds
parameters off by default (chronogram `capitals_only`, role `switch`; metrical licences and
`feminine_ending` on scansion rows, `limerick` `allow_identical`, `ballade` `metre`), of which only
`capitals_only` is on a bench row; declares German on twenty letter rows; and adds or removes no
rule id. Neither release has a **Breaking:** entry.

**The pin (R182).** `denckring[en]==0.6.0`. `unmet_requirements` is imported from `denckring`, so
the bench has no private upstream import left and `tests/test_upstream.py` holds that list empty.
Schema 1.3's `provenance.checkers` is handled as the other per-check provenance fields are. The
golden-case fixture expectations follow the 752-case corpus. `failure_classes.toml` and the
taxonomy guard are re-checked; no rule moved. If the everyday lexicon's digest changed, each
suite whose constants hold it appends to its snapshot history and bumps its version, as
CLAUDE.md requires; if it did not, no snapshot moves. Results under 0.6.0 are comparable with
0.4.0 results exactly where R185 finds no move.

**A fingerprint pins what decides a verdict (R183).** A suite's fingerprint (R157) no longer
includes package or data distribution versions: `denckring_provenance` joins the fields left out
of it (as `upstream_source` already is) and stays in the manifest as a record. A new manifest
field, `checker_versions`, maps every row an instance names, and every row it delegates to
transitively (`Meta.composes`; a `multiple_constraint`'s entries), to its `checker_version`, as
`Report.provenance.checkers` reports it; it is computed when the instances are minted, so a run
whose calls all failed has it too, and a test holds it equal to the union of the reports' maps on
the fixture run. The bench's word data already enters the fingerprint through each suite's
constants (the everyday lexicon's SHA-256; transforms' word data), so the pack's `graded_words`
and `nouns` are covered; the `files` digest, which moves with any data edit, stays out, because a
data change that can move a verdict bumps that row's `checker_version` (ADR 0061). This trusts
upstream's bump contract, which its verdict-fingerprint guard checks on golden texts only; R185 is
the bench's own check of it at each pin change. A manifest written before this ruling (no
`checker_versions`) keeps the fingerprint it had, computed as before, so headline versions "1" to
"3" still match the runs they were chosen on. A release that moves no drawn row's checker
version, no word data the bench draws from and no bench template leaves every fingerprint
unchanged.

**Word source by digest (R184).** `word_source` names the `graded_words` digest
(`PackProvenance.digests`) instead of `denckring-en-data==<version>`, so the record says which
words were drawn from and not which release shipped them.

**Re-scoring carries results across a pin (R185).** `denckring-bench rescore RUN.json --out
NEW.json` re-mints the run's plan from its manifest (seed, `n`, level, suite, limit) under the
installed versions, re-checks every stored answer with the bench's checks (word floors and
ceilings included), re-renders every prompt the run sent (repair and turn feedback included) and
compares all three with the stored run. Instances are compared as a multiset of unit keys
(R178), not by position: a run's order is not part of the task, and denckring 0.6.0 reorders the
pool (its new external golden cases change which rows sort first) without changing a draw
(amended 2026-10-15). It refuses, writing nothing, if any instance or prompt
differs (a changed lexicon shows here: the suite would no longer draw what the run
answered), and if any verdict, score or set of violation rules moves it writes nothing and lists
every move. Otherwise it writes a new run file: the stored calls, answers and accounting
unchanged, the recomputed reports, a manifest under the installed versions with
`checker_versions` (R183), and `rescored_from` (the source file's name and SHA-256). The source
file is never edited. Record fields the installed pool decides and no verdict reads
(`row_external_proof`, `family`) are taken from the installed pool and each change is printed, not
refused (amended 2026-10-15). A re-scored run keeps the source's model, sampling, protocol and seed, so it
pools and complies as the source did; `bench_source` is the re-scoring checkout.

**Headline "4", carried over (R186).** The five headline suites' protocol 1 runs (Sonnet 5.5,
gemma4 e4b and gpt-oss 20b, seeds 1-3) are re-scored under 0.6.0. If R185 finds no move,
`report --criterion` is applied to the re-scored runs and headline version "4" records the
suites it chooses with their R183 fingerprints, bound to protocol "1", with the same reference
models; version "3" is not edited. Any move stops the carry-over and comes back to the user, and
so does a changed lexicon digest (R182): the stored runs answered instances that re-minting under
0.6.0 would no longer draw, so they do not represent the suite as it is now defined. This
amends R177: the first set bound to protocol 2 becomes version "5".

**Validation, carry-over (2026-10-15).** The 45 protocol 1 runs of the five headline suites
(`runs/p1-gemma4-*`, `runs/p1-gptoss-*`, `runs/power-sonnet-*`; seeds 1-3; chronogram,
constraints-hard, lipograms, lipograms-length, vigilance) were re-scored with `rescore` into
`runs/rescored-060-final/`; `runs/rescored-060/` holds superseded pre-fix outputs (36 files from
the code before the R185 multiset amendment) and is not used. Before re-scoring, `report
--criterion` on the stored runs reproduced headline "3" (gpt-oss 0.527, Sonnet 0.423, gemma4
0.069), so the pre-D17 fingerprints were unchanged. The 9 constraints-hard runs were first
refused for pool order alone (41 instance differences each, a positional shift and nothing else)
and carried over after the R185 amendment; all 45 then re-scored with no instance, prompt,
verdict, score or violation-rule difference, and the lexicon digest (R182) unchanged. `report
--criterion` on the re-scored runs chose the same five suites with the same per-suite scores as
on the stored runs. Verdicts and headline scores did not change; the fingerprints did, as R183
intends, and in the 9 constraints-hard runs five rows (chronogram, double_acrostic,
pangrammatic_lipogram, sestina, telestich) now have external golden proofs under 0.6.0, so their
records' `row_external_proof` and the runs' `by_proof` aggregates changed (no `family` changed).
The fingerprints: chronogram
`36325c74d124effc`, constraints-hard `81c6e8250ae19e32`, lipograms `7cb42bbb37435cf2`,
lipograms-length `2467e27e32028998`, vigilance `ef997dda2c8b68cd`. Headline "4" scores: gpt-oss
0.527 (0.488-0.564), Sonnet 0.423 (0.387-0.459), gemma4 0.069 (0.052-0.087), the same as "3".

**Validation, protocol 2 matrix and headline "5" (2026-11-26 to 2026-11-28).** Every run is from
bench `bf769cb` (0.1.0 plus docs), denckring 0.6.0, protocol 2, `--reasoning high`, seeds 1-3,
English and German. Each paid batch had the user's yes. The models were Sonnet 5.5 ($63.19 by
the price table) and three cheap models ($19.30): Haiku 5.5 ($7.79), gpt-6-luna ($2.84) and
Mistral Small 4 (`mistral-small-2603`, $8.67). The two local models were gemma4 e4b and gpt-oss
20b, with gpt-oss's truncation at 32000 tokens accepted by the user. Gemini 3.8 Flash and Mistral
Large 4 were smoked and left out by the user: their answers ran to 13k-32k tokens, at about $100
and $120 for the batch. Haiku's first pass stopped at "credit balance too low", and its 17 missing
runs were rerun at the same commit after a top-up.
`report --criterion` on the English runs of the six models admits the same five suites, so
headline "5" records them, bound to protocol "2" with the six as reference models. English only:
a headline set is in one language (R194). The fingerprints are chronogram `c6a261ccdcc35e36`,
constraints-hard `afd1db04c853f953`, lipograms `0bab44cd33719d35`, lipograms-length
`d259c6bff6be264e` and vigilance `0f0163862b5189c1`. Strict pass@1, pooled:

| Model | Single, hard | Lipograms | Length ladder | Vigilance | Chronogram | Headline "5" |
|---|---|---|---|---|---|---|
| gpt-oss 20b | 0.705 | 0.519 | 0.380 | 0.620 | 0.278 | 0.500 (0.461-0.540) |
| Sonnet 5.5 | 0.788 | 0.157 | 0.250 | 0.324 | 0.648 | 0.434 (0.398-0.469) |
| Haiku 5.5 | 0.689 | 0.037 | 0.056 | 0.139 | 0.333 | 0.251 (0.221-0.281) |
| Mistral Small 4 | 0.576 | 0.046 | 0.102 | 0.324 | 0.102 | 0.230 (0.200-0.260) |
| gpt-6-luna | 0.742 | 0.046 | 0.056 | 0.093 | 0.046 | 0.197 (0.174-0.220) |
| gemma4 e4b | 0.364 | 0 | 0 | 0.046 | 0 | 0.082 (0.064-0.101) |

gpt-oss truncates 173 of its 564 English answers (length ladder 62 of 108) and still leads.
Haiku truncates 29 of 108 on the length ladder and Mistral Small 12; the others hardly at all.
gpt-oss's German runs finished after the set was chosen (2026-11-29). On the German runs of all
six models, the criterion admits all five `-de` suites (chronogram-de `71293b9914cfd371`,
constraints-hard-de `0b1e834a12897e9b`, lipograms-de `48487a787a23c5ce`, lipograms-length-de
`b7bf14b2aa118b3f`, vigilance-de `e5d0a02b314cf796`). No German set is written here (R194; D20,
R205, writes it). The order changes in German. Unweighted five-suite means of strict pass@1 (not a
headline):

| Model | Single, hard | Lipograms | Length ladder | Vigilance | Chronogram | Mean |
|---|---|---|---|---|---|---|
| Sonnet 5.5 | 0.844 | 0.333 | 0.259 | 0.611 | 0.667 | 0.543 |
| Haiku 5.5 | 0.667 | 0.278 | 0.139 | 0.528 | 0.343 | 0.391 |
| gpt-oss 20b | 0.531 | 0.296 | 0.241 | 0.537 | 0.269 | 0.375 |
| gpt-6-luna | 0.615 | 0.019 | 0.037 | 0.370 | 0.009 | 0.210 |
| Mistral Small 4 | 0.385 | 0.019 | 0.009 | 0.139 | 0 | 0.110 |
| gemma4 e4b | 0.292 | 0.019 | 0 | 0.157 | 0 | 0.094 |

gpt-oss truncates more in German: 185 of 528 answers, against 173 of 564 in English. Its
lipograms-de loses 45 of 108 answers to the cap, and lipograms-length-de 69.
In English, gpt-oss passes 78% of the lipograms and 89% of the vigilance answers it finishes;
no other model passes more than 36% of either. Its median output there is about 26,000 tokens
per answer, against Sonnet's 3,900. A reading, not a ruling: its lead goes with how much it
spends on an answer, and in German more of that spending hits the cap.

**Diagnostic, Sonnet at effort `max` (2026-12-01, off protocol).** The bench's scale stops at
`high`, so the frozen set's English seed 1 lipograms and vigilance prompts (72) were sent outside
the bench (`runs/sonnet-max-frozen.py`, git-ignored): the bench's own request with
`output_config.effort` `max` and the same 32000-token budget, graded with `score` (R204), about
$20.50 at the table's price. Strict pass@1 on the same instances, Sonnet `high` / Sonnet `max` /
gpt-oss: lipograms 0.139 / 0.472 / 0.583, vigilance 0.306 / 0.250 / 0.583. At `max` the median
answer used the whole budget: 19 of 36 lipograms and 27 of 36 vigilance answers hit the cap and
all of them fail, while every answer that finished passes (17 of 17, 9 of 9). Letter avoidance
rises with what the model spends on an answer; at 32000 tokens Sonnet at `max` runs out on most
answers, so the budget, not the effort, binds vigilance.

The frozen set (D19) was also answered through Codex on the user's ChatGPT plan: `gpt-6.1-sol` at
effort high, shell tool disabled, read-only sandbox, empty working directory (all 1092 units, no
tool calls). The answers were graded with `score`. They are off protocol (R204) and never
headline. Strict pass@1, English / German: single hard 0.818 / 0.802, lipograms 0.435 / 0.639,
length ladder 0.861 / 0.843, vigilance 0.481 / 0.509, chronogram 0.972 / 0.843.

**Chronogram's case switch (R187).** `capitals_only` is listed in `prompt_omissions.toml`: it is
left at its default (off), and the template already states that every numeral letter counts in
either case (R102). No template byte changes.

**A compose run pins the rows it can draw (R196, 2026-10-18).** R183's map named the rows a run's
instances name, but a `--compose` seed draws only some of the rows its composites may hold (at
easy, compose 2, seed 3 draws 19 of the 20 eligible rows; seeds 1 and 2 draw all 20), so its seeds
got different fingerprints and did not pool. A compose run's `checker_versions` now also names
every row of an allowed shape among its rows at its level (`checkers.suite_rows`, the rows
`composition.eligible_rows` gives), with their delegates; `run` and `rescore` both compute it so.
A run that does not compose is unchanged, so no fingerprint of a run made so far moves (no compose
run exists under 0.6.0). `tests/test_checkers.py` holds two seeds that draw different rows to one
fingerprint.

### D18. A German template set (added 2026-10-17)

Asked for by the user on 2026-10-09 (decision 4: German before the first release) and ordered on
2026-10-15 after D17. On 2026-10-17 the user said "implement it" in reply to a scoping note, and
left the choices in that note to the rulings below. Each one follows the note's recommendation.
This section covers the first German set: the five headline suites. Transforms, turns, positions
and composition stay English-only for now and refuse `--lang de` before any call.

**What denckring 0.6.0 offers in German.** Read on 2026-10-17 with `denckring[de,de-frequency]`
installed. Of the 44 English mintable pool rows, 36 declare `de`, and every one of them has a
satisfied German golden case. Every row the five headline suites draw is among them (chronogram,
consonantal_lipogram, and vigilance's six rows). Eight pool rows are English-only: anaphora,
epistrophe, pantoum, sator_square, sentence_length_constraint, sestina, single_sentence and
snowball_sentence. The German `graded_words()` needs the `de-frequency` extra, which carries the
Leipzig corpora (CC BY). The pack then publishes the table's `graded_words` digest, so R184
needs no change. The table lists 101 296 words, all lower-case (nouns and names are
case-folded), in six equal bands; band 10 holds 16 883 of them. The German letter checkers fold
case, ä to a, ö to o, ü to u and ß to ss (two letters). Two exceptions apply: prisoners_constraint
counts ä, ö, ü and ß as tall or deep letters, and the alphabet (`alphabet()`) is the 26 ASCII
letters. `word_frequencies()` is not available in German.

**English stays as it is (R188).** No English prompt, constant, version, snapshot or fingerprint
changes. German text, constants and versions are per-language entries beside the English ones:
the English constants functions return exactly what they returned before, and every English
snapshot and headline "4" fingerprint is unchanged. The existing snapshot tests and the
`report` reproduction on `runs/rescored-060-final/` hold it.

**The dependency (R189).** The pin becomes `denckring[en,de,de-frequency]==0.6.0`.
`de-wiktionary` (CC BY-SA) serves only rows the bench never draws and is not installed. The README
credits the German frequency data (Leipzig Corpora Collection, CC BY) beside the English sources.

**The German lexicon is the English filter (R190).** `mint.lexicon("de")` is `graded_words()`
at band <= `WORD_BAND` (10), ASCII lower-case letters only, as in English. The checkers fold ä, ö,
ü and ß, so in an ASCII word the letters the bench counts are exactly the letters the checker
counts. A word with an umlaut would make `free_words`, the letter counts and the witnesses
disagree with the checker. The cost is the band's words with an umlaut or ß. The prompts still
let the model use them under the stated fold. Case-folded names stay in the lexicon: it is a
writability proxy and a source of letter strings, and a drawn target that happens to be a place
name is still a word of the language. The ASCII filter also keeps every drawn target a plain
letter string. `word_source` keeps its form, so a German manifest names the German digest.

**German draws (R191).** Every sampler that reads the pack or the lexicon draws German as it
draws English. Four kinds of English-specific choice get German values, each chosen by the same
rule as the English one and frozen in code with a test holding it:
- **Vowels.** Vowel draws use the pack's vowels that are in its alphabet (a, e, i, o, u), since
  the checkers count ä, ö and ü as their base vowels. In English the set is unchanged.
- **Letter sets.** The lipogram suites draw from the nine commonest German letters, `enisratdh`,
  and vigilance's banks from the ten commonest, `enisratdhu`. Both come from Beutelspacher's
  table (*Kryptologie*, 7th ed., 2005, p. 10, as reproduced in German Wikipedia's
  "Buchstabenhäufigkeit"). Vigilance's univocalic vowels are those of a, e, i, o, u that leave
  at least `MIN_WORDS` everyday German words, computed and then frozen.
- **Liponym words.** A hard liponym forbids the ten commonest German word forms (Leipzig
  Wortschatz top list, 2001: der, die, und, in, den, von, zu, das, mit, sich). A medium one
  forbids the bench's curated list of common German words. Like the English list, it is taken
  from the same top list, holds words of at least three letters in the everyday band, and leaves
  out names, abbreviations and units.
- **Letter frequencies.** `letter_frequencies.de.toml` holds Beutelspacher's table with ß's share
  added to s. The table counts ä, ö and ü as ae, oe and ue. The checker's fold (ä to a) therefore
  differs from the table's reading by that e. Its version hash is separate from the English
  file's.

A row whose level setting (`levels.toml`'s proof claims) does not hold in German at the tested
seeds is excluded in German with a reason (`level_unproven`), not reworded.

**German text (R192).** Each English template file the five suites read has a German
counterpart, `prompts.de.toml`, `lipograms.de.toml`, `lipograms-length.de.toml` and
`chronograms.de.toml`, written for the bench. The constraints file covers the 36 rows. The
wrapper text gets German entries: fence instruction, floor line, repair feedback, ceiling
feedback, the `count` and `blind` modes, and the format messages. Rule ids stay as they are,
because they are identifiers. A German template that names letters states the fold the checker
applies: case does not matter, ä counts as a, ö as o, ü as u, and ß as ss. There are exceptions.
Snowball and reverse_snowball count ß as one letter, so they state no fold (see "Rulings during
the build"). Prisoners_constraint, liponym and chronogram state claims of their own. The
prisoners_constraint template names ä, ö, ü and ß among the letters to avoid. The liponym
template forbids the word capitalised too. The chronogram template says that ä, ö, ü and ß hold
no numeral. The guards that
hold English templates to their checkers run over every packaged language: every placeholder
names a parameter, every parameter is stated or excused, no example passes, and clause marks are
named. A German test holds each fold claim to the installed checker. The German text was written
by Claude and needs a fluent reader's review before any paid German run. That review is recorded
here when done.

**Per-language versions and snapshots (R193).** Each suite version becomes per-language:
`*_TEMPLATE_VERSIONS: dict[Lang, str]`, whose `"en"` entry is the existing constant, and the
manifest records the run's language entry. German starts every version at "1". Each German
suite has its own snapshot, `tests/data/<suite>-snapshot.de.json`, with the same append-only
history. Its constants hold the German lexicon's SHA-256, so new German word data fails it.

**German results are separate (R194).** A run's language is in its manifest, so a German suite
has its own fingerprint. `report` labels a non-English run with the language as a suffix
(`lipograms-de`). English labels are unchanged, and the two languages never pool. A headline set
is in one language. A German headline is a later version chosen by `--criterion` on German power
runs. No German headline set is written by this section. (D20, R205, writes it.)

**What German refuses (R195).** `run --lang de` with `--suite transforms`, `turns` or
`positions`, or with `--compose`, refuses before any call, saying the suite has no German
templates. The pool's English-only rows are excluded as `language: not offered in de`, as
`phase1_pool` already does.

**Rulings during the build.** The German snowball and reverse_snowball templates do not carry
the fold sentence: those checkers count ß as one letter, so ß as ss would be false there.
`levels.LEVEL_UNPROVEN` excludes German charade, pangrammatic_window, snowball and
reverse_snowball at medium and hard (`level_unproven: <level> setting not shown satisfiable in
de`), since the bench has no German witness for those settings. The German medium liponym words
(`mint.COMMON_WORDS_DE`) are the Leipzig top list's ranks 11 to 160 that have three or more
letters and are in band 10, less names, units and abbreviations (the constant's comment lists
every word left out). "worden" is not in band 10, so it is left out. The German letter sets follow
Beutelspacher's ranking (`enisratdh`, `enisratdhu`, with ß counted apart from s in the ranking). The
German frequency table sums to 1.0031 and is not renormalised. The English pin tests were changed
only in what they hash, the `"en"` entry, and their values are identical. The German repair
feedback quotes found and expected values in ASCII JSON quotes (the shared `_quote`), not „…“.
Its found and expected values also carry upstream's English checker text (for example
`erwartet "4 letters"`), and its score has an English decimal point. All three are left for the
fluent reader's review. All German text (templates, wrapper text and
feedback) needs that review before any paid German run.

**Validation, 2026-10-17.** With the fake backend, each German suite (constraints at easy and at
hard, lipograms, the length ladder, chronogram and vigilance) runs at `--n 2`, seed 1. Each
manifest records `lang: "de"` and the German versions and constants, and `rescore` finds no move
(`tests/test_german_runs.py`). A German run is labelled with the suffix (`lipograms-de`) and never
pools with an English run of the same model. `--suite transforms`, `turns`, `positions` and
`--compose 2` refuse with `--lang de`, exit 2, and write nothing. English is unchanged (R188).
`report runs/rescored-060-final/*.json --criterion` again yields the same five suites under
headline "4"'s five fingerprints, with gpt-oss 0.527, Sonnet 0.423 and gemma4 0.069.

**Validation, local smoke (2026-10-18).** gemma4 e4b, seed 1, protocol 1, from bench 75c2909
(`runs/smoke-de.sh`, outputs `runs/smoke-de-gemma4-*.json`): all six German runs completed with
no extraction or refusal failures beyond one server stop. Strict pass@1: constraints-easy-de 0.500
(36 units; English gemma4 0.580), constraints-hard-de 0.125 (32 units; English 0.282),
lipograms-de 0 of 12 (avoidance ratio 0.633), lipograms-length-de 0 of 8, chronogram-de 0 of 6,
vigilance-de 0 of 12. gemma4 is at the floor on the four letter suites in German, as it is in
English. This is a smoke test (one seed, small n) and chooses no headline.

**Validation, German power runs (2026-10-19).** gemma4 e4b and gpt-oss 20b, seeds 1-3, the five
headline suites with `--lang de` at the English power runs' sizes, from bench 3fa6f20, clean
(`runs/power-local-de.sh`, outputs `runs/p1de-*.json`), at the run defaults (`--reasoning high`,
protocol 2). Strict pass@1, gemma4 / gpt-oss: chronogram-de 0.000 / 0.231, constraints-hard-de
0.375 / 0.583 (96 units each), lipograms-de 0.000 / 0.306, lipograms-length-de 0.000 / 0.259,
vigilance-de 0.093 / 0.463 (108 units each, except constraints-hard-de's 96); the five-suite
means are 0.094 and 0.368. `report --criterion` admits all five suites (fingerprints
chronogram-de `a08f8bd24851219b`, constraints-hard-de `b1e0fb07e4c77e99`, lipograms-de
`06fd678f79504c25`, lipograms-length-de `9a9bd3c80477fd3f`, vigilance-de `3284c04756f0c91c`).
gpt-oss ran up against the 32000-token limit often: between 23% (chronogram-de) and 66%
(lipograms-length-de) of its answers were truncated, against at most 14% in its English runs.
Those English runs were made at Ollama's default level, `medium` (protocol 1), so the two
languages are not compared at one level for gpt-oss; gemma4 has a single thinking level, and
its German scores are close to its English ones (constraints-hard 0.375 against 0.318,
vigilance 0.093 against 0.028, 0 on the other three in both). No German headline set is
recorded until the fluent review of the German text. (The review was done on 2026-11-01; D20,
R205, records the set.)

**gpt-oss in German at `medium` (2026-10-21).** One seed (1), the same five suites, from bench
8de678d, clean, `--reasoning medium` (`runs/power-local-de-medium.sh`, outputs
`runs/p1demed-gptoss-*.json`). Strict pass@1, German at `medium` / German at `high` / English
at `medium`, all seed 1: chronogram 0.361 / 0.194 / 0.389, constraints-hard 0.688 / 0.625 /
0.727, lipograms 0.389 / 0.306 / 0.583, lipograms-length 0.333 / 0.306 / 0.222, vigilance 0.583 /
0.444 / 0.667; five-suite means 0.471 / 0.375 / 0.518. Truncations fell to 1-6 per suite (3% to
17%), as in English. Most of the German drop at `high` came from the level, not the language;
what is left (lipograms 0.389 against 0.583) is within one seed's intervals. This seed is outside
the `high` runs' fingerprints and pools with no other German run.

Seeds 2 and 3 (2026-10-22) ran from bench 58495d5, a commit later than seed 1's that changes
only these docs; seeds pool only from one bench commit (`bench_source` is compared, `_check`),
so `report` pools seeds 2 and 3 and refuses seed 1 beside them. Strict pass@1 over seeds 2-3,
German / English (`medium`, same seeds): chronogram 0.333 / 0.389, constraints-hard 0.562 /
0.739, lipograms 0.486 / 0.542, lipograms-length 0.306 / 0.222, vigilance 0.611 / 0.764. Adding
seed 1 by hand (units, not `report`): German 0.343, 0.604, 0.454, 0.315, 0.602, mean 0.464,
against English 0.389, 0.735, 0.556, 0.222, 0.731, mean 0.527 (headline "4"'s gpt-oss score).
German is about 0.06-0.13 lower on four suites and 0.09 higher on the length ladder.

**Fluent review (2026-11-01).** The user reviewed the German text
(`runs/german-prompts-for-review.md`) and approved it unchanged. A German headline set and paid
German runs no longer wait on it.

### D19. Frozen instances and the checker audit (added 2026-11-01; R197-R204)

The release path (roadmap decision 1: the tool first, without model results) needs two things
D2 does not give: instances an outside user can score against without re-minting, and evidence
that the checkers' verdicts on real answers match a person's.

**The frozen set (R197).** The published instance set is the headline suites' instances of
seeds 1-3, in English (headline "4") and German (the five `-de` suites of D18's power runs).
It is stored, versioned and published beside the tool. D2 still holds for runs: a run mints
its instances, and the frozen set is those same seeds written down, so a frozen instance and
its minted twin have one `unit_key`. Building it is later work.

**The audit sample (R198).** 100 real answers: 80 English from headline "4"'s 45 runs
(`runs/rescored-060-final/`) and 20 German from D18's German power runs (`runs/p1de-*`, seeds
1-3, gemma4 and gpt-oss). `denckring-bench audit-sample` draws them (`audit.draw`, seed 1). Each
language's quota is spread evenly over its (suite, model) cells (15 English, 10 German). Each
cell's share is half answers the bench failed and half it passed, and where one kind runs
short the other fills in. Only scored answers are drawn: an answer without a checker report has
nothing to audit. The sample is balanced and not representative, so its agreement is not a
population error rate. The drawn sample is committed as
`docs/audits/2026-11-01-checker-audit/sample.json`: 69 answers the bench failed and 31 it
passed, because gemma4 seldom passes (72 after R200).

**The audit procedure (R199).** The reader sees each answer's prompt and text, without the model
or the bench's verdict, and first gives a blind verdict (meets the prompt, breaks it, unsure).
The blind verdict is then locked. After it, the reader sees the bench's verdict, its violations
(marked in the text where they have an offset) and the word count against any floor. The reader
then gives a final verdict and an optional note on why they still disagree: the checker is
wrong, or the prompt allows both readings. A letter highlighter (case and accents folded) is
there for the reader to use. It shows no checker output. The tool is a private claude.ai page
whose verdicts sit in its own database. It is tooling and not the record: the verdicts are
exported to `docs/audits/2026-11-01-checker-audit/verdicts.json`, and `denckring-bench
audit-score` reports agreement from the committed files. It reports agreement blind and final,
overall, by suite, by language and by the bench's verdict, and lists each remaining
disagreement. The reader wrote the bench and is not an independent auditor. A second reader on
a subset would strengthen the result and is optional.

**Unreadable items dropped (R200, 2026-11-01).** After six verdicts the reader found the audit
too tedious where a verdict takes counting rather than reading. Items a person cannot judge by
reading are dropped from the sample after numbering, so the other items keep their ids and the
verdicts already given carry over (`audit.readable`). Dropped are the rows in
`audit.UNREADABLE_ROWS` (chronogram's numeral sum, pangrammatic window, belle absente,
eodermdrome, paragram) and answers the bench failed on the word floor alone. The committed
sample shrinks from 100 to 72 (61 English, 11 German; 46 the bench failed, 26 it passed); the
same runs, quotas and seed reproduce it. The dropped 28 are 19 chronograms, 6 other unreadable
rows and 3 floor-only fails, so the audit no longer covers the chronogram checker or the word
floor: those rest on their tests. The page's one verdict on a dropped item (a001) is not
exported.

**The audit stopped at 35 verdicts (R201, 2026-11-01).** The reader stopped there; there will be
no further verdicts. The audit is scored on the verdicts given, and the 40 unjudged items stay
unjudged. `verdicts.json` holds the 32 verdicts on items in the sample. The other three were
judged on the page before R200 dropped their items: a001 (chronogram, bench fail, reader fail),
a003 (pangrammatic window, bench pass; blind fail over a supposedly missing "h", final pass) and
a004 (German paragram, bench pass, reader unsure).

`audit-score` on the 32 (26 English, 6 German; 24 the bench failed, 8 it passed):

| | blind | final |
|---|---|---|
| agree, of decided verdicts | 25/28 | 28/29 |
| reader unsure | 4 | 3 |

- **One checker disagreement, a034** (`supervocalic`, German, gpt-oss). The prompt asks for
  "ein Wort oder eine Wendung" with each of a, e, i, o, u exactly once. The answer "Beausiö" is
  not a word, and the checker passed it because it does not check that words exist. The prompt's
  plain reading asks for a real word, so this is a prompt the checker reads more leniently. It
  stays open: either the template says any string of letters counts, or the row gains a word
  check.
- **Three unsure** (a016 and a024, prisoner's constraint; a044, letter bank, all vigilance): the
  reader could not decide.
- **The reader changed after seeing the bench's verdict** on a027 and a029, from blind pass to
  final fail, and on a050 from unsure to fail. The checker found stray letters the reader had
  missed, so its strictness was right.

One disagreement in 32 is evidence about the checkers, not an error rate: the sample is
small, balanced and not representative (R198), and the reader wrote the bench. The audit does
not cover the chronogram checker, the word floor or the four other dropped rows (R200).

**The supervocalic prompts follow the checker (R202, 2026-11-01).** a034 showed the prompt asking
for "a word or phrase" while `supervocalic` accepts any letters. The user chose to change the
text in both languages so that it says what the checker accepts: a string of letters, as one word or
several, that need not be a real word. `PROMPT_TEMPLATE_VERSION` goes from "5" to "6" and the
German entry from "1" to "2", and `levels.toml`'s reason for the row follows. Every suite's
manifest records the prompt template version, so all five headline suites get new fingerprints,
not only constraints-hard. Headline "4" stays as recorded: its runs ran the old text. The next
headline set comes from the protocol 2 matrix, which reruns every suite anyway. The row is now
trivially satisfiable ("aeiou"). It was close to saturated already (16 of 18 headline answers
passed), and a dictionary check would have to come from upstream. The user's fluent review
approved the reworded German text on 2026-11-25.

**The frozen set's form (R203).** The frozen set is `frozen/v1/<label>.jsonl` at the repository
root, one file for each of the ten headline labels (five English, five `-de`). Each line is one
planned instance of seeds 1, 2 and 3, in seed and then plan order: `unit_key`, `label`,
`lang`, `seed`, `index`, `instance` (its JSON) and `prompt`, the exact first prompt a run
sends. Each label is planned with the arguments of its headline runs: constraints at `hard`
with n 1, lipograms (size ladder) and the length ladder with n 9, chronogram with n 18,
vigilance with n 6. `frozen/v1/manifest.json` records the frozen version ("1"), the denckring
version, the template versions, and each file's line count and SHA-256. `denckring-bench
freeze` writes the set. A test rebuilds it and compares the bytes, so any change that
would move a frozen instance or prompt fails until a new frozen version is written. Old
versions stay as they are. Publishing it (for example as a Hugging Face dataset) waits
for the release and needs the user's yes.

**Scoring outside answers (R204).** `denckring-bench score FROZEN.jsonl ANSWERS.jsonl
--model-id NAME --out-dir DIR` grades answers produced by any harness. Each line of
`ANSWERS.jsonl` is `{"unit_key", "answer"}`, the model's raw reply to that unit's prompt. Per
seed, the command re-mints the label's plan, refuses if the keys differ from the frozen file's,
and runs the ordinary `run` path with a model that replies from the answers file. A unit with no
answer is recorded as an error. The output is one ordinary result file per seed, which
`report` reads. Its backend is `answers` and its manifest records the answers file's SHA-256.
Such a result is always off-protocol: the bench did not make the calls, so it never counts
toward a headline.

### D20. Headline sets per language (added 2026-12-01; R205)

The user chose this design on 2026-12-01: each language has its own set file and its own versions.

**Each language has its own headline set (R205).** English stays in `data/headline.toml`, and its
versions continue at "5". German is `data/headline.de.toml`, and its versions start at "1".
`headline.HEADLINE_VERSIONS` names the current version of each (`{"en": "5", "de": "1"}`), and
`headline.load_sets()` reads them. Every non-English version names a protocol. `report` prints the
English `headline v<N>` line for every model (a model with only German runs gets `headline v5:
none (missing: ...)`), and a `headline-<lang> v<N>` line (`headline-de v1`) only for a model with
a pooled suite in that language. Each pooled line is judged under
its own language's set and that set's protocol. R194 stands: no set mixes languages, and the two
languages are never averaged together (the charts' row order excepted, R215). A new German set is a new version of `headline.de.toml`,
chosen by `--criterion`, appended to `HISTORY_DE` in `tests/test_headline.py`, and never edited.

**Validation, German headline "1" (2026-12-01).** The set is German version "1", protocol "2",
with the five `-de` suites, each at the fingerprint `--criterion` printed on the protocol 2
matrix (the fingerprints are in the D17 section "Validation, protocol 2 matrix and headline 5",
with the per-suite table, and in `headline.de.toml`). The reference models are Haiku 5.5, Sonnet
5.5, gemma4 e4b, gpt-6-luna, gpt-oss 20b and Mistral Small 4, at `high`, seeds 1-3. No new run
was paid for: `report` read the existing runs under the new code. The German means are those of
the D17 table, with the intervals `report` prints: Sonnet 0.543 (0.504-0.581), Haiku 0.391
(0.353-0.430), gpt-oss 0.375 (0.335-0.416), luna 0.210 (0.181-0.239), Mistral Small 0.110
(0.087-0.135), gemma4 0.094 (0.070-0.118). The same six models' English headline "5" is
unchanged: gpt-oss 0.500, Sonnet 0.434, Haiku 0.251, Mistral Small 0.230, luna 0.197, gemma4
0.082. The order differs by language, as D17 already recorded, so the two numbers are never
combined.

**Validation, Gemini 3.1 Flash-Lite and Inkling 2 Mini (2026-12-03 to 2026-12-06).** Two more
models under protocol 2, at `high`, seeds 1-3, the five headline suites in English and German.
Every run is from bench `4f1d8f7`, which adds only the Flash-Lite price to `bf769cb`'s code,
with denckring 0.6.0. Each pools under headline "5" and German headline "1", at the fingerprints
those sets record. Neither model is a reference model, and neither set changes.
- `gemini-3.1-flash-lite` (paid, the user's yes; the user set a $20 cap and later approved the
  German half beyond it): $22.68 by the price table, plus about $0.35 lost when the prepaid
  credit ran out mid-batch. The user had asked for `gemini-2.5-flash-lite`, but the API answers
  404 ("no longer available to new users") to a new key. The credit ran out on the German
  batch's first pass, and five runs ended in HTTP 402. The batch script set them aside, and
  they were rerun at the same commit after a top-up. Only 1 of 1092 answers was truncated, and 2
  German answers were refused. Mean thinking per answer was 7,200-23,900 tokens, highest on the
  chronogram.
- `inkling-2-mini` (Thinking Machines, open weights, 26B MoE, IQ4_NL, local): Ollama 0.40.19,
  which reports the model's thinking levels, so the run sends `think: "high"`. gemma4's and
  gpt-oss's runs are from Ollama 0.24.0. Its median answer took 85-257 s, and the matrix took
  57 hours of wall clock. 21 of 564 English and 22 of 528 German answers were truncated at 32000
  tokens, most often on the length ladder. No answer was stopped by the server.

Five English Flash-Lite runs recorded `bench_source.dirty: true` at the right commit. A sandboxed
command was running beside the batch, and the sandbox's empty placeholder files made the tree
look dirty. They were rescored (R185) on the clean tree: nothing moved, and the originals are
kept (`runs/dirty-placeholders/`).

Strict pass@1, pooled, English then German:

| Model | Single, hard | Lipograms | Length ladder | Vigilance | Chronogram | Headline |
|---|---|---|---|---|---|---|
| Flash-Lite, "5" (en) | 0.909 | 0.991 | 0.787 | 0.944 | 0.898 | 0.906 (0.882-0.929) |
| Inkling, "5" (en) | 0.917 | 0.926 | 0.852 | 0.815 | 0.907 | 0.883 (0.856-0.910) |
| Flash-Lite, "1" (de) | 0.844 | 0.991 | 0.815 | 0.917 | 0.870 | 0.887 (0.859-0.913) |
| Inkling, "1" (de) | 0.781 | 0.907 | 0.898 | 0.833 | 0.852 | 0.854 (0.824-0.884) |

Both lead every earlier model by far: the best before were gpt-oss at 0.500 in English and
Sonnet at 0.543 in German. A reading, not a ruling: the separating suites that chose the sets
are near the ceiling for these two, so the headline is close to saturation for the newest small
models (Roadmap workstream 4, "plan for saturation"). Sampled Flash-Lite lipogram answers were
read by hand: they are short, plain sentences that really avoid the letters, not artifacts of
extraction or checking.

**Validation, Qwen 3.8, Qwen4, Mistral 5 Flash and Mistral 5 Nano (2026-12-13 to 2026-12-21).**
Four more models under protocol 2, seeds 1-3, the five headline suites in English and German,
each pooling under headline "5" and German headline "1" at the fingerprints those sets record.
None is a reference model, and neither set changes.
- `qwen4:35b-a3b` (local, Ollama 0.40.21, family `qwen4exp`) at `high`, and `qwen3.8:27b` (local,
  Ollama 0.40.21) at `medium`, because it reports no `high` (levels off, low, medium, xhigh; R167
  refuses a level a model lacks, never replaces it, and `xhigh` is not on the bench's scale). Both
  at bench `93fb798`, split across two GPUs, with the user's daily pauses. Qwen4 truncated 123 of
  564 English and 189 of 528 German answers at 32000 tokens, most of them on the chronogram (its
  median chronogram answer used the whole budget). Its other failures are real violations: on
  the lipograms it writes ordinary prose that uses the forbidden letter about ten times a text.
- Qwen 3.8 often ends its thinking with an ordinary stop and writes no answer: 286 of 564 English
  and 332 of 528 German answers are empty with `done_reason: stop`, not truncated (3 and 0
  were). The same seed does it again, and it does so with Ollama's draft model off, so it is the
  model's behaviour, and each empty answer is a failed instance. Among the answers it did write,
  it passes 0.81 (vigilance) to 0.97 (lipograms) in English, and 10 of 10 on the chronogram,
  close to Inkling 2 Mini. Its score
  should be read beside its empty-answer rate.
- `mistral-5-0-flash` and `mistral-5-0-nano` (paid, the user's yes) at `high`. Their first
  matrices, at `93fb798`, lost up to 24% of German answers to `finish_reason: "error"`, which led
  to R214. These matrices are from `bba1bcc`, which retries it, and are the ones that pool; the
  first ones are kept, not pooled. The retry recovered every such answer; two Nano answers the
  server cut without a finish reason stay failures (R166's rate, 0.009 on two German suites).
  Flash cost $6.15 and Nano $3.25 by the price table, besides $5.63 and $2.59 for the first
  matrices.

Strict pass@1, pooled, English then German:

| Model | Single, hard | Lipograms | Length ladder | Vigilance | Chronogram | Headline |
|---|---|---|---|---|---|---|
| Mistral 5 Flash, "5" (en) | 0.886 | 0.787 | 0.574 | 0.861 | 0.954 | 0.812 (0.782-0.843) |
| Mistral 5 Nano, "5" (en) | 0.924 | 0.583 | 0.519 | 0.907 | 0.833 | 0.753 (0.720-0.786) |
| Qwen 3.8 @medium, "5" (en) | 0.652 | 0.639 | 0.491 | 0.259 | 0.093 | 0.427 (0.390-0.463) |
| Qwen4, "5" (en) | 0.591 | 0.037 | 0.019 | 0.185 | 0.028 | 0.172 (0.147-0.197) |
| Mistral 5 Flash, "1" (de) | 0.854 | 0.639 | 0.426 | 0.806 | 0.778 | 0.700 (0.664-0.736) |
| Mistral 5 Nano, "1" (de) | 0.885 | 0.639 | 0.435 | 0.889 | 0.852 | 0.740 (0.705-0.774) |
| Qwen 3.8 @medium, "1" (de) | 0.552 | 0.519 | 0.380 | 0.241 | 0.028 | 0.344 (0.307-0.381) |
| Qwen4, "1" (de) | 0.510 | 0.074 | 0.046 | 0.556 | 0.009 | 0.239 (0.209-0.270) |

Both Mistral 5 models lead every reference model, below Flash-Lite and Inkling 2 Mini; Nano
leads Flash in German. Qwen 3.8 is just below Sonnet in English (0.434) and below Sonnet, Haiku
and gpt-oss in German; Qwen4 is above only gemma4 in English and above luna, Mistral Small and
gemma4 in German. Qwen 3.8's result is at `medium`, so it is kept
apart from the `high` results (R177).

### D21. Publishing the protocol 2 results (added 2026-12-08; R206-R213)

The user decided on 2026-12-08 to publish the current results, first as a Hugging Face dataset,
with the GitHub repository made public at the same time. This reverses decision 1 of 2026-10-09
("a public tool first, without model results") for these results only. "Not a leaderboard"
stands: the dataset records what was measured, under which protocol, and how to reproduce it.

**What is published (R206).** Only the protocol 2 matrix: every model with a pooled headline
under the current English set ("5") or German set ("1"). Today that is eight models and 240 runs,
all at `high`, seeds 1-3. `export` enforces a clean bench checkout (the run's, and the one it
runs at), the set's protocol, the fingerprint the set records, and a complete headline per model
and language; it does not fix the level, the seeds or the languages, and the card states which
the data holds. Off-protocol results (Codex on the frozen set, Sonnet at effort `max`) and
older protocols are not published.

**`denckring-bench export` (R207).** `denckring-bench export --out DIR RUN...` writes the dataset
from result files. It writes nothing and fails if any run breaks R206, if the bench checkout it
runs at is dirty or unknown (the card names its commit for reproduction), if two runs repeat a
(model, label, seed), or if `--out` exists. The output is deterministic: the same runs give the
same bytes, with rows sorted and no export timestamp. It contains:
- `answers.jsonl`: one line per answer (record). `instance` is a JSON string.
- `runs.jsonl`: one line per run, with the manifest and the aggregates (JSON strings, whose
  shapes vary between rows and would not load as one schema), the fingerprint, and the source
  file's name and SHA-256.
- `headlines.jsonl`: one line per model and language, with the headline, its interval and the
  pooled suites. It is computed by the same code as `report`.
- `raw/`: the result files byte for byte.
- `README.md`: the dataset card.

**JSONL, not Parquet (R208).** The bench gains no dependency. The Hugging Face viewer reads
JSONL, and each file is a config of the dataset.

**The card (R209).** The card states the headline tables, the protocol, the reproduction route
(the bench commits named in `runs.jsonl`, `report` and `score`), the limits (the 32000-token
budget binds some models, the headline nears saturation, one protocol only), and a note that
each answer is a provider's model output under that provider's terms. It also carries a canary
string, so a crawler that honours canaries can leave the dataset out of training data. The
dataset is CC-BY-4.0; the code stays Apache-2.0.

**Where (R210).** The Hugging Face dataset is `dsenzel/denckring-bench-results`. The token comes
from direnv and `pass` (`HF_TOKEN`, `huggingface/token`); `KAGGLE_API_TOKEN` is wired for a later
Kaggle mirror. Each public step (upload, making the repository public) waits for the user's yes.

**The README (R211).** The README stops saying "this release publishes no scores". It gains the
two headline tables and a link to the dataset.

**Charts (R212, added 2026-12-09).** Three charts, drawn by the bench as SVG from the dataset's
own rows, so a figure cannot disagree with the table it shows: the headline per model with its
interval, English and German side by side; strict pass@1 per model and suite, as a heatmap per
language; and the lipogram length ladder (strict pass rate at each target length, per model and
language). `export` writes them into the dataset (`images/`) and the card shows the headline
chart. `denckring-bench charts DATASET --out DIR` draws the same files from an exported dataset;
the README's copies under `docs/img/` are drawn that way. No plotting dependency (R208 holds):
the SVG is written by hand, with a light and a dark colouring.

**Chart order, colours and marks (R215, added 2026-12-21).** Decided by the user on 2026-12-21,
after the charts and the README table were sorted by the English headline alone. The charts and
the README table order models by the mean of a model's headlines over the languages it has
(`charts.model_order`; ties by model id). That mean is a sort key only: no chart shows it, and
the README's column for it is labelled as the order, not as a score. R194's "never averaged"
stands for scores: no headline, set or criterion combines languages. The charts write their
colours as literal values rather than CSS custom properties, which some viewers (Inkscape, some
image tools) ignore and drew every mark black; the automatic theme keeps its dark-mode override.
German marks are diamonds and English marks circles, so the two languages differ without colour.

**What became of each answer (R216, added 2026-12-22).** Decided by the user on 2026-12-22, to
explain the ranking from the published rows. Each answer of a headline suite has exactly one
outcome (`outcomes.outcome_of`), the first that matches, in this order: a strict pass, refused,
the call failed (`error`), cut off at the token budget (`truncated`), no usable answer (nothing
extracted or several candidates: extraction status `empty`, `ambiguous` or none), the checker
passed but a stated length was missed, otherwise a broken rule. The cause comes before its
symptom: an answer cut off at the budget is usually also empty and counts as truncated. A
model's share of each outcome is the mean over the headline's suites with the headline's equal
weights, so the pass share is the headline and a row adds up to 1; `outcomes.breakdown` refuses
rows whose pass share is not the published headline, so the table cannot disagree with it. "Pass
of graded" (the pass share among the answers that were graded: pass, rule broken, length missed,
averaged over the suites) shows how a model does when it answers; a model may answer mostly the
easier instances, so it is an explanation and never a score. `denckring-bench analyse DATASET`
prints the outcome table and the three most broken rules per model and language;
`charts.outcome_chart` draws the shares (`outcomes.svg`, one of `draw_all`'s files), its seven
fills the reference categorical palette's first seven slots in stack order, validated as
adjacent pairs in both modes; the dataset card carries both. Published scores of other
benchmarks (`--external FILE`, `external.py`) are printed beside the headlines, each with the
variant its source measured and whether that is the bench's reasoning level, and never combined
with the bench's numbers: with the few models a source covers at a matching level, no
correlation is computed. The scores read on 2026-12-22 are in
`docs/report/artificial-analysis-2026-12-22.toml`.

**The public repository (R213, added 2026-12-09).** The user decided on 2026-12-09 that the
project names its author by the handle `senzelden` everywhere (package metadata, citation, card),
with no full name or e-mail in tracked files; commit identities stay as they are. The repository
gains CI like `denckring`'s (lint, type check, tests on 3.11-3.14, build), Dependabot for
Actions and uv, a `CITATION.cff`, and no absolute local paths in tracked files.

On 2026-12-10 the user decided that `.envrc` and `CLAUDE.md` are not tracked. `.envrc.example`
carries generic `pass` entry names, and the contributor facts `CLAUDE.md` held move to a tracked
`CONTRIBUTING.md`, which R89's import guard now reads (the R84 and R89 mentions of CLAUDE.md
mean this file from then on). History was rewritten to drop a personal `pass` entry path from
`.envrc`; every bench commit a run records before the rewrite resolves through
`docs/history-rewrite.md`, which maps old commits to new.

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
branch, English only (on the released 0.3.1 since 2026-09-30: 127 rows, 77 eligible, 33
unmintable, the same 44 in the pool):

- The pool is 133 rows less 43 Tier B, 4 not offered in English and 3 whose pack lacks
  `pos`. That leaves 83 eligible, and less the 39 unmintable (D2) it is **44 rows**. A row
  also needs an English prompt template and a satisfied golden case the pack can check, and no
  row fails on those today. `denckring-bench pool` prints the rows and every exclusion by reason.
- `denckring-bench run --fake --fixture-params --seed 1` runs the whole loop offline, for
  free. It uses each row's renderable golden cases as instances (32 instances over 32 rows,
  since 12 rows have no fixture whose hint placeholders are all set and whose other
  parameters are at their defaults: a case like `pangram` with `perfect` would grade a
  stricter task than its prompt states) and a fake model that
  answers with their golden texts, so every stage is exercised against a known outcome of
  `pass@1` 1.0.
- A live run is `denckring-bench run --seed N` without `--fake` (plus
  `--allow-unreleased-upstream` if `denckring` is installed from a checkout, D1). It calls the Anthropic API
  once per instance (44 at the default `n=1`), plus up to `K` more per failed instance with
  `--repair-rounds K` (D5), and **spends money**.
- **First live runs, 2026-09-29.** A 5-instance smoke run and one full run, both
  `claude-sonnet-5-5` at effort high, seed 1, `n=1`, no repair rounds. The full run
  (`runs/full-seed1-n1.json`, git-ignored; upstream `feature/hint-audit` at `8af1e3a`, after
  the hint audit in `docs/audits/2026-09-29-hint-audit.md`) scored 42 of 44 instances: `pass@1`
  0.857, `pass@1 strict` 0.818, `score@1` 0.993, extraction-failure rate 0.045 (two answers
  that corrected themselves in a second fenced block). One seed and one sample per row: this
  shows the loop runs live, not how the model ranks.
- **First live repair run, 2026-09-30.** Same model, effort, seed and rows, `--repair-rounds 2`,
  on PyPI `denckring` 0.3.1 with the bench-owned templates (`runs/full-seed1-n1-k2.json`,
  git-ignored). Round 0 scored 40 of 44: `pass@1` 0.875, `pass@1 strict` 0.795, extraction-failure
  rate 0.091 (four answers with a second, corrected fenced block, which R30 leaves unrepaired).
  All 5 scored failures were repaired: `repair@k` 0.875 / 0.975 / 1.000 for k = 0, 1, 2 over the
  40 scored instances, 6 repair calls, none unscored or rejected by the API, so replaying earlier
  turns with their thinking works live. One repair is suspect as a measure of the model: on
  `word_square` the checker's lexicon rejected the Latin Sator square (`sator`, `arepo`), and the
  model swapped in another square.

- **Difficulty validation, 2026-09-30: hard does not separate.** `claude-sonnet-5-5`, effort
  high, seed 1, `n=3`, no repair, `--max-tokens 32000`, bench `a673901`
  (`runs/val-easy-seed1-n3.json`, `runs/val-hard-seed1-n3.json`, git-ignored). Easy: 127 of 132
  scored, `pass@1` 0.811 (Wilson 95% 0.734–0.870), strict 0.780, `score@1` 0.978. Hard: 130 of
  132 scored, `pass@1` 0.815 (0.740–0.873), strict 0.803, `score@1` 0.977; the 300-word floor
  was met by every scored answer (length-met rate 1.000), and open rows moved only from 0.758
  to 0.734. Failures at both levels are almost all `excluded_letter` (17 and 18): the
  letter-avoidance rows (lipogram, univocalic, bivocalic, consonantal and serial lipograms)
  fail at any length, and the rest pass at any length. Length and harder draws, as built, add no
  measurable difficulty for this model; the levels stay, but the headroom has to come from
  elsewhere.
- **Local models, 2026-10-01: the benchmark separates models, and hard separates weaker
  ones.** Ollama 0.24.0 on one RTX 5070 Ti, seed 1, `n=3`, no repair, `--max-tokens 16000`,
  `num_ctx` 32768, each model's own sampling, bench `280c97d` (`runs/local-*-seed1-n3.json`,
  git-ignored). `gemma4:e4b-it-q4_K_M` with thinking: easy 131 of 132 scored, `pass@1` 0.573
  (Wilson 95% 0.487–0.654), `score@1` 0.823; hard 131 scored, `pass@1` 0.275 (0.206–0.357),
  `score@1` 0.689, length met 0.846, open rows 0.600 → 0.169. `apertus-8b:latest` with
  `--num-gpu 99` (R59; its Modelfile forces the CPU): easy 107 scored, `pass@1` 0.196
  (0.132–0.281), strict 0.159, extraction failures 0.189; hard 104 scored, `pass@1` 0.067
  (0.033–0.132), strict 0.053, length met 0.635. Against Sonnet's 0.811/0.815 the three models
  do not overlap at either level, and failures spread over every class instead of
  `excluded_letter` alone. Seven apertus calls (3 easy, 4 hard) are errors: the model
  degenerates into a repeated token (`k k k …`) and Ollama returns an unfinished answer
  (`done: false`, no `done_reason`), on CPU as on GPU; these are the model's failures, which
  `pass@1 strict` counts. With thinking, gemma4's outputs are comparable in length to Sonnet's
  (median 635 tokens at easy); apertus answers short (median 53) and often outside a fence.
- **Composition and transforms on local models, 2026-10-01.** Same setup as the entry above,
  bench `b5d2d5c` (`runs/local-{gemma4,apertus}-{compose2-easy,compose3-easy,transforms-easy,
  transforms-hard}-seed1-n3.json`, git-ignored). gemma4 (thinking): `--compose 2` `pass@1` 0.462
  (Wilson 95% 0.379–0.547), mean component pass rate 0.667; `--compose 3` 0.432 (0.350–0.517),
  component rate 0.727; against 0.573 for single rows. The joint rate is about the product of the
  component rates, so constraints fail roughly independently, and k = 3 is no harder than k = 2
  here because its shapes lean on lexical rows, which gemma4 meets more often than frames (D8's
  stated cost of R68). apertus: 0.053 (0.023–0.117) and 0.062 (0.029–0.130), component rates
  0.195 and 0.292, extraction failures 0.28, against 0.196 single. Transforms (18 instances per
  run, six rows × 3): gemma4 0.444 easy (0.246–0.663) and 0.333 hard (0.163–0.563), passing
  column reading and haikuization and failing slenderizing and boustrophedon at both levels;
  apertus 0 of 18 and 0 of 12 scored (6 unscored at hard). At n = 3 a transform run is too small
  to separate levels: a paid run should use n = 10 (60 instances).
- **Composition and transforms on Sonnet, 2026-10-01: neither adds headroom as built.**
  `claude-sonnet-5-5`, effort high, seed 1, no repair, `--max-tokens 32000`, bench `955ed22`
  (`runs/sonnet-{compose2-easy-seed1-n3,compose3-easy-seed1-n3,transforms-easy-seed1-n10,
  transforms-hard-seed1-n10}.json`, git-ignored). `--compose 2`: 126 of 132 scored, `pass@1`
  0.770 (Wilson 95% 0.689–0.835), mean component pass rate 0.877; `--compose 3`: 129 scored,
  0.791 (0.713–0.852), component rate 0.925; single rows were 0.811 (0.734–0.870). Every frame
  passes at 0.9 to 1.0; failures are again almost all `excluded_letter` (24 of 31 and 24 of 28
  failure-class counts), so conjunction does not compound for this model: it meets the frame and
  slips on the letters as it does alone. Transforms are unmeasurable on the Anthropic API as
  built: the API refused 29 of 60 easy instances and all 60 hard ones (`stop_reason` `refusal`,
  categories `bio` 66 and `general_harms` 22, cut off after a few characters), every
  boustrophedon and N+7 instance included. The rewrites whose output reads as scrambled text
  (reversed lines, shifted nouns, deleted letters) of word-salad sources are refused; column
  reading and haikuization were not. The 31 scored easy answers pass 0.935 (0.793–0.982). The
  refusals are the platform's classifiers, not the model's skill, and the bench records them as
  refusals (unscored), as D5 requires; but a transform suite whose hard level is entirely refused
  measures nothing for this provider. Sources that read as ordinary prose are the obvious next
  test.
- **Prose sources do not avoid the refusals, 2026-10-02.** A 12-call probe (scratch, not
  committed; Sonnet 5.5, effort high) swapped the word-salad source of boustrophedon, N+7 and
  slenderizing instances for ordinary prose or for generated "the noun verbed the noun near the
  noun." sentences, each proven by `apply`. At 40 words the API refused 1 of 3 prose and 0 of 3
  generated; at 300 words, 2 of 3 and 3 of 3, some after 1,300 to 2,900 output tokens and one
  before any. The classifier reacts to long transformed output, not to the source's look, so the
  source style is not the lever; the length is. Where Sonnet answered, it failed 4 of 6
  (slenderizing every time, boustrophedon on prose), so the transforms themselves are hard for it.
- **Short sources do not avoid them either, 2026-10-02.** A second 12-call probe ran all six
  rows on generated-sentence sources of 80 and 120 words: the API refused 8 of 12 (`bio` 7,
  `cyber` 1), two of them before any output, and every row but haikuization at least once;
  column reading was refused at 80 words and answered ambiguously at 120. With the earlier
  probe and run, no source style or length tried keeps the mechanical-rewrite prompts clear of
  the classifiers, so on the Anthropic API the transform suite measures the classifiers as much
  as the model. The suite stays as built for other providers (D5 counts a refusal as unscored,
  and `pass@1 strict` as a failure); for Anthropic models its refusal rate is the finding, and
  headroom above Sonnet has to come from elsewhere.
- **Prosody gives no headroom; multi-letter lipograms do, 2026-10-02.** A 30-call probe
  (scratch, not committed; Sonnet 5.5, effort high, three samples per prompt) ran seven Tier B
  rows on the bench's templates and three multi-letter lipograms on a probe-local prompt
  ("at least 150 words that never uses any of the letters …", graded by `consonantal_lipogram`,
  which accepts any letter string). No call was refused. Tier B: 15 of 19 scored answers pass
  (0.79, the single-row rate); haiku, tanka and monosyllabic prose pass every time, and two
  limericks were unscored for ambiguous extraction. Of the four failures one is a real miss (a
  limerick rhymed AAAAA), one is the grader's ("awakes" is not in CMUdict and the spelling
  heuristic estimates it at three syllables, so a ten-syllable line fails as eleven; corrected
  2026-10-03, this first blamed "owl", which counts one), and two are strict but defensible
  ("someday" does not rhyme with "bay" on its stressed vowel; "gone"/"dawn" repeats a rhyme
  across quatrains under the cot–caught merger). So prosody adds grader noise and no headroom.
  Multi-letter lipograms pass 2 of 9: forbidden e+t 0 of 3, e+a+s 0 of 3, e+i+s+t 2 of 3, every
  failure one to four stray letters in 150 to 200 words (score@1 0.99 or better), and the two
  passes show the sets are satisfiable. The failure is the one Sonnet already shows on single
  lipograms (`excluded_letter`), made sharper: a lipogram ladder over forbidden-set size is the
  headroom lever, with deterministic, unambiguous grading. Three samples per set are too few to
  order the sets; e+i+s+t beating e+t is within noise.
- **The lipogram suite gives headroom, 2026-10-02.** `--suite lipograms`, seed 1, n=10 per set
  size (40 instances), 150-word floor. Sonnet 5.5 (effort high, template version 3): pass@1 0.150
  (6 of 40, Wilson 95% 0.071–0.291) against 0.811 for the single-row benchmark; score@1 0.996,
  every answer met the floor, nothing refused or unextracted, and every failure is
  `excluded_letter`, a mean of 3.5 stray letters per failed answer (each checked by hand in
  context: real occurrences, no grader noise). By size: 1 letter 0 of 10, 2 letters 2 of 10,
  3 letters 1 of 10, 4 letters 3 of 10. The ladder does not order difficulty: with one letter
  forbidden Sonnet writes longer (174 to 259 words) and loosens, with four it writes close to the
  floor (158 to 168) and is more careful, so the rung is not the difficulty axis, length and
  vigilance are. The suite's headline is its pass@1; `by_size` is reported but not to be read as a
  ladder at this n. gemma4 e4b (think, local, template version 2, which did not yet say numerals
  do not count) scored 0 of 40, a mean of 40 stray letters per answer, so the suite separates the
  two models by an order of magnitude in hits. apertus-8b (local, `--num-gpu 99`, template
  version 3) scored 0 of 31 scored answers (9 unextracted, 7 under the floor), a mean of 261 stray
  letters per answer: it barely attempts the constraint. Pass@1 is 0 for both local models, so the
  suite's headline separates Sonnet from them but not them from each other; the mean hits per
  failed answer (3.5, 40, 261) orders all three. sauerkraut-nemo-12b (local, Mistral Nemo 12B,
  Q6_K, no thinking, `--num-ctx 8192`, template version 3) also scored 0 of 30 scored answers (10
  unextracted, 13 under the floor), a mean of 130 stray letters per failed answer: between gemma4
  with thinking and apertus, so the hit count orders four models where pass@1 orders two.
- **The lipogram suite at n=25, and Opus, 2026-10-06.** denckring 0.4.0, seed 1, 150-word floor.
  Sonnet 5.5 (n=25, 100 instances): pass@1 0.194 (19 of 98 scored, Wilson 0.128–0.283; 2
  unextracted), score@1 0.995, every failure `excluded_letter`, 4.4 stray letters per failed answer,
  1.76 per 100 words. By size, 1 to 4 letters: 0.08, 0.125, 0.20, 0.375. At this n the rung orders
  difficulty backwards, as the n=10 run hinted: fewer forbidden letters, more slips. Opus 5.5 (n=10,
  40 instances): pass@1 0.564 (22 of 39, Wilson 0.410–0.707), flat by size (0.60, 0.50, 0.60,
  0.56), 0.38 stray letters per 100 words, a fifth of Sonnet's. The intervals do not overlap: the
  suite separates the two frontier models, and neither is near the ceiling.
