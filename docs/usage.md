# Usage reference

The full command reference for `denckring-bench`. The [README](../README.md) is the short
introduction; the design authority is `docs/specs/2026-09-07-constraints-benchmark-design.md`.

## Install

`denckring[en,de,de-frequency]` comes from PyPI at the version pinned in `pyproject.toml`; no
sibling checkout is needed.

```bash
uv sync
uv run denckring-bench version
```

The prompt templates are the bench's own (`src/denckring_bench/data/prompts.en.toml`), so a
recorded run's prompts are reproduced by this repository at the commit whose
`PROMPT_TEMPLATE_VERSION` its manifest records. A manifest whose `upstream_source` is set was
made against a `denckring` checkout; check that checkout out at `upstream_source.git_head` to
reproduce it.

## Versions and comparability

The pin is `denckring[en,de,de-frequency]==0.6.0`. Results under 0.6.0 compare with 0.4.0
results where `rescore` finds no move (R185). Results under 0.4.0 are not comparable with
results under 0.3.1 on the rows whose verdicts moved (the syllable rows, snowball and reverse snowball, rhyme-keeping
rows, N+7, positional scoring, `column_reading` (a column followed by appended words now
fails), and the copy refusal on the 14 source rows) or on prompts that
changed (`PROMPT_TEMPLATE_VERSION` 5, `TRANSFORM_TEMPLATE_VERSION` 5). A manifest records the
`denckring` version and every template version, so compare two results only when those agree on
the rows compared. The spec's D12 lists what changed and why.

Positions results at `POSITIONS_TEMPLATE_VERSION` "2" (a target of random letters) do not compare
with "3" (a target of real words, spec D13, R154): the task changed, not only its wording.

## Use

```bash
uv run denckring-bench pool                                  # eligible rows, exclusions by reason
uv run denckring-bench run --fake --seed 1                   # offline, minted instances
uv run denckring-bench run --fake --fixture-params --seed 1  # offline, golden cases; pass@1 1.0
uv run denckring-bench run --seed 1                          # live: SPENDS MONEY
uv run denckring-bench run --fake --seed 1 --repair-rounds 2 # offline, with repair@k
uv run denckring-bench run --fake --seed 1 --level hard      # offline, witness answers
uv run denckring-bench run --fake --seed 1 --compose 2       # offline, two constraints at once
uv run denckring-bench run --fake --seed 1 --suite transforms # offline, rewrite a source text
uv run denckring-bench run --fake --seed 1 --suite lipograms  # offline, avoid 1 to 4 letters
uv run denckring-bench run --fake --seed 1 --suite lipograms --ladder length # 75-600 words
uv run denckring-bench run --fake --seed 1 --suite chronogram # offline, numerals total a year
uv run denckring-bench run --fake --seed 1 --suite vigilance  # offline, the letter rows at length
uv run denckring-bench run --fake --seed 1 --suite turns      # offline, a letter more per turn
uv run denckring-bench run --fake --seed 1 --suite positions  # offline, word telestich vs acrostic
uv run denckring-bench run --fake --seed 1 --suite lipograms --repair-rounds 1 --feedback count \
    --first-answers runs/earlier.json                        # repairs only, on saved answers
uv run denckring-bench run --backend ollama --model gemma4:e4b-it-q4_K_M --reasoning high --seed 1
                                                             # local: a model Ollama serves
uv run denckring-bench run --backend openai --model <id> --reasoning low --seed 1
                                                             # live: OpenAI, SPENDS MONEY
uv run denckring-bench run --backend gemini --model <id> --reasoning medium --seed 1
                                                             # live: Gemini, SPENDS MONEY
uv run denckring-bench run --backend mistral --model <id> --reasoning off --seed 1
                                                             # live: Mistral, SPENDS MONEY
uv run denckring-bench report runs/power-*.json              # pool seeds per model and suite
uv run denckring-bench report runs/power-*.json --criterion --out runs/report-power.json
                                                             # judge headline candidates, save
```

`report` pools saved runs of one model and suite over their seeds (spec D13, R150), refusing runs
that differ in anything but the seed, and prints each suite's strict pass@1 with its interval,
each seed's own rate, and the refusal and truncation rates, then the model's headline. It warns
of a run made from a dirty or unrecorded bench checkout. `--out` writes the pooled suites and
headlines as JSON; `--criterion` judges each suite pooled for two or more models against the
headline criterion and prints the suite's fingerprint (its definition, the model aside).

Each call records its accounting where the provider reports it (R175): thinking tokens, cache
read and write tokens, time to the first token, the provider's request id, retries, and the
served model; the manifest records when the run finished. `report` prints per pooled suite the
median and 95th-percentile latency, the median time to first token, thinking tokens per answer
and the runs' wall-clock time, and the cost per suite and per model (R176). Cost is computed at
report time from the recorded tokens and the list prices in `src/denckring_bench/data/prices.toml`
(versioned; it prints the table's version), never stored in a result. It uses list prices, so it
is an upper bound during a price promotion. Cached input is billed per backend convention: OpenAI
and Gemini input counts include the cached tokens, Anthropic's does not. A model with no price
prints `cost n/a`, and Ollama runs print none. Prices apply from 2026-10-11, so a run started
before that date (every protocol 1 run) prints `cost n/a`. Pooled lines are per reasoning level, named
`model@level` (R177).

Every summary reports a refusal rate (refused answers over instances, R153) beside the
extraction-failure rate that also counts them: it says how much of a strict score is the
provider's classifier. The headline (R156) is the equal-weight mean of strict pass@1 over the
versioned suites in `src/denckring_bench/data/headline.toml`, with a bootstrap interval, printed
only for a model with a result for every one of them under the definition recorded there; until a
set is chosen `report` says so. German has its own set, `headline.de.toml` (R205): for a model
with German runs `report` adds a `headline-de v1: ...` line beside `headline v5: ...`. Each line
is judged under its own language's set and protocol, and the two are never averaged (the
charts order models by the mean of the two, as a sort key only, R215).

A live run calls the Anthropic API once per instance, once per turn in a turns conversation
(`ANTHROPIC_API_KEY`, via direnv), streaming
each request so any `--max-tokens` works. An API or connection error is recorded against its
instance; any other exception ends the run and keeps the journal. If
`denckring` is installed from a checkout rather than PyPI, it also needs
`--allow-unreleased-upstream`; the manifest then records that checkout's commit. Results are written to `runs/` unless `--out` is
given.

`--backend ollama` runs a model served by a local Ollama server (`--ollama-url`, default
`http://localhost:11434`) instead: each model's own sampling defaults, the instance's seed as
`options.seed`, `--max-tokens` as `num_predict` (thinking included; default 32000, run protocol
1) and `--num-ctx` (default 40960, at least `--max-tokens` + 1024 and at most the model's context
length). `--reasoning off|low|medium|high` (default `high`, spec D15) is the level on every
backend: a model that reports levels (or a known family, gpt-oss) gets it as `think`, one that
only thinks takes `off` (`think: false`) or `high` (`think: true`), and one that cannot think
takes `off` only, so it needs `--reasoning off` (the default `high` is refused); a level the model lacks is refused. Replies are streamed. `--num-gpu N` sets the layers offloaded to
the GPU (unset: the model's own setting; apertus-8b's is 0, CPU only, so pass e.g. `--num-gpu
99`). The manifest records the server version, the model's
digest, family, size, quantisation and Modelfile `parameters` (its sampling defaults); check that
nothing else is loaded (`ollama ps`) before a run you mean to time.

`--backend openai|gemini|mistral` (spec D15) call the provider's API directly over HTTP, with no
SDK and no default model: `--model` is required. The key comes from the environment, wired
through `.envrc` with direnv and `pass` (copy the tracked `.envrc.example` to `.envrc`, which
git ignores): `OPENAI_API_KEY` (`pass insert api/openai`),
`GEMINI_API_KEY` (`pass insert api/google`), `MISTRAL_API_KEY` (`pass insert api/mistral`); a
missing key refuses the run before any call. Point your `.envrc` at another entry to reuse an existing
key. `--reasoning off|low|medium|high` (default `high`,
R167) is one scale on every backend, and each backend sends exactly one provider setting for a
level:

| level | Anthropic | OpenAI | Gemini | Mistral | Ollama |
|---|---|---|---|---|---|
| off | `thinking: {type: disabled}` | `reasoning.effort` `none` | `thinkingBudget` 0 | `reasoning_effort` `none` | `think: false` |
| low, medium, high | `output_config.effort` | `reasoning.effort` | `thinkingLevel` | `reasoning_effort` | the level as `think` (`think: true` for `high` on a model with thinking but no levels) |

A level a model does not take is refused, never replaced by another: on the APIs (Anthropic's
included) the provider's 400 stops the run (R170), exit 2 with its message, and the journal keeps
the records made so far. Opus 5.5 and Sonnet 5.5 refuse `--reasoning off` (thinking disabled),
and `gpt-6.1-sol` refuses `off` (`reasoning.effort` `none`), so such a run stops at its first
call. Wrong model ids and bad keys stop it the same way. Rate limits and server
errors are retried with backoff (R171); an exhausted quota, or Anthropic's credit-balance 400, is
recorded as a model error.

`report` prints `protocol 1` for a model whose runs follow the run protocol and `off protocol 1:
...` with the departures otherwise; from headline version 3 a model's headline needs compliant
runs. Beside the refusal rate, `run` and `report` print the share of calls stopped by the server
(`stopped by server=`: an Ollama stream that ended without its final chunk, counted as a
failure). `run` refuses a suite excluded for its provider (`data/exclusions.toml`) unless
`--allow-excluded` is given, and `report` names the excluded suites a model has no result for.

`--samples K` (default 1, spec D16, R180) asks each instance K times, each sample its own chain,
so a live run makes K times the calls; a unit is then the mean of its samples, intervals are
Wilson's over the units, and `report` prints `samples=K` and the sampling share, the part of the
variance of unit verdicts that is sampling noise rather than difference between instances.
`samples` is not part of a suite's fingerprint; seeds pool only at one K.

`report --compare A B` (each `model` or `model@level`, R179) pairs two models on the instances
they share, by unit key (R178), and prints per suite and for the headline the paired difference
in strict pass rate (A minus B) with a two-stage bootstrap 95% interval and, where both have one
sample per instance, McNemar's exact p. A suite whose fingerprints differ is left out; the
headline difference needs the set's fingerprints and protocol.

The `--out` JSON of D16 and later writes each pooled suite's units as floats (sample means, 1.0
and 0.0 at K = 1) and adds `unit_keys`, `unit_rows`, `samples` and `sampling_share`, so it differs
from an earlier `--out` of the same runs in those fields only. At K > 1 the positions gap's
`pairs=` counts sample pairs (K per instance pair) and prints no McNemar p.

`--repair-rounds K` feeds back each failed answer's violations (its word-floor miss first), or a
format message for an answer with no text to check, up to K times, and reports `repair@0..K`. Each round is another API call per instance still unsatisfied, so a live
run can make up to `(1 + K)` times as many calls; the live run prints that range before it starts.

`--level easy|medium|hard` (default `easy`, the benchmark as it was) draws harder parameters and
gives each open row (the model chooses the length) a word floor of 100 or 300 words, stated in
the prompt; an answer under it fails and scores `checker score * words / floor`. Row shapes and
the evidence each harder setting is satisfiable are in `src/denckring_bench/data/levels.toml`.

`--compose 1|2|3` (default 1, the single-row benchmark) asks for one text meeting 2 or 3
constraints at once: composites of distinct rows drawn with the level's samplers, each proven by
a witness when it is drawn, as many as a single run plans. A composite passes only if every
component does (and its floor, when every component is open); the summary adds the mean
component pass rate and each row's pass rate as a component. Roles and excluded pairs are in
`src/denckring_bench/data/composition.toml`. It combines with `--level` and `--repair-rounds`,
not with `--fixture-params`.

`--suite transforms` (default `constraints`) runs the transform suite instead: the model rewrites
a given source text by a mechanical rule (delete a letter, reverse every second line, keep every
nth word, read a column, keep line ends, N+7 within a printed word list), graded by the row's
checker against that source. The source is seeded lines of eight everyday words, 40, 120 or 300
words at `--level easy|medium|hard`, shown in a labelled block after the task; each instance's
answer is proven by `denckring.apply` when it is minted, and the fake answers with it. A
transform run is its own headline (the summary adds pass@1 by row, pass@1 among fenced
answers and the commonest violation rules), never mixed into the
constraints pass rate. It combines with `--level`, `--n` and `--repair-rounds`, not with
`--compose` or `--fixture-params`. Templates: `src/denckring_bench/data/transforms.en.toml`.

`--suite lipograms` runs the lipogram suite: a passage of at least 150 words (numerals do not
count) that never uses a drawn set of 1, 2, 3 or 4 letters from `etaoinshr`, in any case or
accented form, graded by `consonantal_lipogram` and the floor. `--n` instances are minted per set
size, and each set leaves at least 250 everyday words to write with; each instance is proven by a
witness built from those words when it is minted, and the fake answers with it. A lipogram run is
its own headline (the summary adds pass@1 by set size and the mean forbidden letters per failed
answer), never mixed into the constraints pass rate. It is easy only and combines with `--n` and
`--repair-rounds`, not with `--level`, `--compose` or `--fixture-params`. Template:
`src/denckring_bench/data/lipograms.en.toml`.

The vigilance suites below (spec D11) are each their own headline, minted and easy only; they
take no `--level` but `easy`, and refuse `--compose` and
`--fixture-params`. Every letter-avoidance suite's summary
adds pass@1's Wilson interval, forbidden letters per 100 words and the avoidance ratio against
generic English letter frequencies (`src/denckring_bench/data/letter_frequencies.toml`), each
with its interval.

`--suite lipograms --ladder length` (the default ladder is `size`, the suite above) asks for the
same two-letter set per seed at 75, 150, 300 and 600 words, each within a window of W to ⌈1.1·W⌉
words; an answer above the window fails as `above_word_ceiling`. The summary adds each rung and
the fitted slip rate per word with W50, the length at which pass@1 would be one half. `--n`
counts seeds; each seed is asked at every rung. Template:
`src/denckring_bench/data/lipograms-length.en.toml`.

`--suite chronogram`: at least 100 or 150 words whose Roman-numeral letters (i, v, x, l, c, d,
m, added, never subtracted) total a year drawn from 1000 to 3000, the same year at both
lengths. The summary adds the totals' distance from the year. Template:
`src/denckring_bench/data/chronograms.en.toml`.

`--suite vigilance`: the pool's whole-alphabet letter rows (`univocalic`, `bivocalic`,
`letter_bank`, `prisoners_constraint`, `tautogram` at 150 words; `serial_lipogram` without a
floor), with their constraints prompts; `--n` instances per row, the summary per row.

`--suite turns`: one story over 4 turns of 80 to 100 words, each turn forbidding one more
letter without restating the earlier ones, then a single-turn control with the final set at
320 to 352 words. A conversation is 4 calls. The summary adds conversation pass@1, each turn's,
the retention of the letters a turn no longer states, and the control's. No repair: it refuses
`--repair-rounds`, `--feedback` and `--first-answers`. Template:
`src/denckring_bench/data/turns.en.toml`.

`--suite positions`: a text of exactly 40 or 60 words whose words' last letters (telestich) or
first letters (acrostic) spell a drawn target, the same target for both kinds at one seed. The
target is a run of everyday words spelled only with letters both kinds can use, 40 or 60 letters
in all (the 40-letter target is the 60's prefix); the prompt names the words and spells their
letters out (spec D13, R154). The
summary adds each kind and length and the paired gap, acrostic minus telestich, with
McNemar's exact p. Template: `src/denckring_bench/data/positions.en.toml`.

`--limit N` keeps these suites' pairs whole, so N must be a multiple of one seed's group: 2 for
turns (a conversation and its control), positions (both kinds) and chronogram (both lengths), 4
for the length ladder (every rung). Any other N is refused before a call.

`--feedback located|count|blind` (with `--repair-rounds`; default `located`, the feedback above)
sets what a repair round tells: `count` gives the score and the number of violations per rule,
no places or values; `blind` says only that the text fails the task. One run has one mode, and
the summary's repair line names it. Every suite but turns takes it.

`--first-answers PATH` (with `--repair-rounds`) replays a saved result's first answers as round 0
instead of asking for them, grades them afresh and asks only for repairs, so feedback modes
compare over the same answers. The saved run must match this one in model, backend, sampling,
seed, `--n`, suite, ladder, every template version and the checker's provenance, and have a
record for every planned instance; otherwise nothing is written. An Anthropic answer goes back
as text, without its thinking, and one with no text as a fixed placeholder, so compare replayed
runs with one another, not with a live run.

## Scoring answers from your own harness

`frozen/v1/` holds the headline suites' instances of seeds 1-3, in English and German, one JSONL
file per suite label (spec D19, R203). Each line is one unit: its `unit_key`, `seed`, `index`
and `instance`, and `prompt`, the exact first prompt a run sends. Send each `prompt` to your model
as one single-turn user message, and write one line per unit to an answers file:

```json
{"unit_key": "cd38e8df67456e4d", "answer": "the model's raw reply, fence and all"}
```

Answer by `unit_key`, not by prompt: two units can share a prompt (they differ in their mint seed).
Then grade the answers:

```bash
uv run denckring-bench score frozen/v1/vigilance.jsonl answers.jsonl \
    --model-id my-model --out-dir scored/my-model-vigilance
```

`score` re-mints each seed's plan and refuses (exit 2, nothing written) if it is not the frozen
file's, or if the answers file has a malformed line, a repeated `unit_key` or one not in the
frozen file. It then grades through the ordinary run path and writes
`<label>-seed<N>.json` per seed into the new `--out-dir` (refused if it exists), which `report`
reads. A unit without an answer is recorded as that unit's error. The result's backend is
`answers`, and its manifest records the answers file's SHA-256 and the frozen version. Such a
result is always off-protocol: the bench did not make the calls, so it never counts toward a
headline.

Four things to know. One answers file goes with one frozen file: keys from other labels are
refused. A `frozen/vN` is scorable only by a bench that still mints it; the refusal names the
bench's frozen version. Scored results match headline "5"'s fingerprints, and `report` names
them off protocol, so they get no headline. `sampling.max_tokens` in a scored result's manifest is
nominal: the bench made no calls.

## Exporting results as a dataset

`denckring-bench export --out DIR RUN...` writes the published dataset (spec D21, R206-R213)
from result files:

```bash
uv run denckring-bench export --out results-dataset runs/p2-*-seed?.json
```

It writes `answers.jsonl` (one line per answer, with its verdict, `is_control` and `sample` to
regroup the rows into the headline's units), `runs.jsonl` (one line per run: manifest,
aggregates, fingerprint, bench commit, the source file's SHA-256), `headlines.jsonl` (one line
per model and language, the numbers `report` prints), `raw/` (the result files byte for byte)
and `README.md`, the Hugging Face dataset card. The output is deterministic: the same runs give
the same bytes.

`export` refuses (exit 2, nothing written) a run on a dirty or unknown bench checkout, a
repeated (model, suite, seed), two files of one name, a suite outside its language's current
headline set or at another fingerprint, a run off that set's protocol, a model whose headline in
a language is incomplete, and an existing `--out`. It writes into a temporary sibling directory
and renames it at the end, so a failure leaves no partial dataset. It also writes the charts
into `images/` (below), and refuses a dataset the charts cannot draw (one model at two reasoning
levels in one language).

### Charts

`denckring-bench charts DATASET --out DIR` draws the charts from an exported dataset's own rows
(spec D21, R212), so a figure cannot disagree with the table it shows:

```bash
uv run denckring-bench charts results-dataset --out docs/img
```

- `headline.svg`: each model's headline with its 95% interval, English and German side by
  side.
- `suites.svg`: strict pass@1 per model and suite, one heatmap per language.
- `lipogram-length.svg`: the `lipograms-length` pass rate at 75, 150, 300 and 600 words, one
  panel per model.
- `outcomes.svg`: what became of each answer (R216), one stacked bar per model and language;
  `analyse` below prints the same numbers as tables.

Each comes in three files. `NAME.svg` follows the viewer's colour scheme and is transparent.
`NAME-light.svg` and `NAME-dark.svg` are fixed and sit on an opaque rounded surface (white or
`#191919`), so they read on any page; the README picks one by GitHub's theme with a `<picture>`
element. `export` writes all twelve files to `images/`, the same bytes `charts` writes, and the
dataset card embeds `images/headline-light.svg`. The SVG is written by the bench itself, with no
plotting library; the files in `--out` are overwritten and nothing else there is touched.

## What became of each answer

`analyse` explains a dataset's headlines from its own rows (spec R216):

```bash
uv run denckring-bench analyse results-dataset \
    --external docs/report/artificial-analysis-2026-12-22.toml
```

It prints Markdown, per language: the share of each outcome per model (pass, rule broken, length
missed, no usable answer, truncated at the token budget, call failed, refused; each answer has
exactly one, and the Pass column is the headline), with "Pass of graded", the pass share among the
answers that were graded, which explains a score and is never one; then the three most broken
rules per model. `--external` adds a TOML file of another benchmark's published scores beside the
headlines, each with the variant its source measured, and a `*` where that is not the bench's
reasoning level. Nothing is written; `outcomes.svg` (above) draws the same shares.

## German

`--lang de` runs the five headline suites in German (spec D18): `constraints` (the 36 pool rows
that declare German, at easy, medium and hard), `lipograms` (both ladders), `chronogram` and
`vigilance`. Their templates are `src/denckring_bench/data/prompts.de.toml`,
`lipograms.de.toml`, `lipograms-length.de.toml` and `chronograms.de.toml`. A German template
that names letters states the checker's fold: case does not matter, ä counts as a, ö as o, ü as u
and ß as ss. There are exceptions. Snowball and reverse_snowball count ß as one letter, so their
templates state no fold. Prisoners_constraint, liponym and chronogram state claims of their own:
umlauts and ß are tall or deep letters, the word is forbidden capitalised too, and umlauts and ß
hold no numeral. Transforms, turns, positions and `--compose 2` or `3` have no German templates and
are refused before any call. At medium and hard the German pool also leaves out charade,
pangrammatic_window, snowball and reverse_snowball, because the bench has no German witness for
those settings. A German result is labelled with the language (`lipograms-de`,
`constraints-hard-de`) and never pools with an English one. A headline set is in one language;
German headline "1" is `headline.de.toml`, and `report` prints it as `headline-de v1`.

```bash
uv run denckring-bench run --fake --seed 1 --lang de --suite lipograms   # offline, in German
```

The German text was written by Claude and approved by a fluent reader on 2026-11-01. The
supervocalic template was reworded after that review (R202), and the rewording was approved on
2026-11-25.

German word frequencies come from the Leipzig Corpora Collection (Universität Leipzig, CC BY),
through denckring's `de-frequency` extra (`denckring-de-frequency`).
