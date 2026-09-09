# A constraints benchmark for language models: design

**Status:** drafted 2026-09-07. Not yet implemented.
**Depends on:** `denckring` 0.1.0, published to PyPI 2026-09-07.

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

**Cost:** `rule` strings are explicitly *not* stable upstream (the README says so).
The taxonomy must therefore be built as a mapping this repository owns, and
expected to need maintenance across `denckring` releases.

### D6. Prompts come from the catalogue, not from a model

`prompt_hints` is populated for all 156 rows in all three languages, author-written.
A prompt is that hint plus the instance's rendered parameters. Nothing in the
prompt path is model-generated, so the benchmark does not measure one model's
paraphrase of a task.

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
were produced by the implementation they test. `denckring eval` reports that split on
its own third line. Raising it is the single most valuable thing that can be done for
this benchmark's credibility, and it happens in the other repository.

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

## Phase 1

Tier A only, one model, `pass@1` and `score@1`, no repair loop, results to JSON.
Enough to prove the loop end to end: mint an instance, render a prompt, call a
model, extract the text, check it, aggregate. Everything in D5 beyond `score@1`,
and tiers B and C, come after that works.
