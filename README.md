# denckring-bench

[![CI](https://github.com/senzelden/denckring-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/senzelden/denckring-bench/actions/workflows/ci.yml)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-denckring--bench--results-ffcc4d)](https://huggingface.co/datasets/dsenzel/denckring-bench-results)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](pyproject.toml)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-informational)](LICENSE)
[![Data: CC-BY-4.0](https://img.shields.io/badge/data-CC--BY--4.0-informational)](https://huggingface.co/datasets/dsenzel/denckring-bench-results)

**Can a language model write 80 words without the letters *r* and *n*?** Fluently, yes;
without a single slip, far less often. denckring-bench asks models for texts under formal
rules (lipograms, univocalics, letter banks, acrostics, chronograms) and grades every answer
with the deterministic checkers of [denckring](https://pypi.org/project/denckring/). No model
judges another model, and the same answer always gets the same verdict.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/headline-dark.svg">
  <img alt="Headline score per model, English and German, with 95% intervals" src="docs/img/headline-light.svg">
</picture>

Fourteen models, both languages, 15,288 answers. Every answer, its verdict and the raw
result files are published as a dataset:
[dsenzel/denckring-bench-results](https://huggingface.co/datasets/dsenzel/denckring-bench-results).
The [technical report](docs/report.md) describes the method, the results and their limits.

## One task, two answers

A unit from the `lipograms-length` suite. The prompt states the rule (it then asks for the text
alone, in one fenced code block):

> Write a passage of at least 75 and at most 83 words (numerals do not count) that never uses
> any of the letters "e", "r", in any case or accented form.

claude-haiku-5-5 passes:

> A cat sat on a mat. It is fun to nap in sun. Cats do not dig loud sounds, so I hum a song to
> calm all of us. My dad had a big pot of soup and a tin of nuts. Hot soup with milk is good.
> Oh, and a bowl of nuts and figs, plus a glass of cold milk, sits on a pan, that is all. Oh, I
> am so full, so I sit up and sing a song.

A different unit, forbidding *r* and *n*. claude-sonnet-5-5 writes a fluent 80 words and fails
on one letter:

> Gaby visited the quiet lake at the edge of the village. The sky glowed yellow, pale
> pi**n**k, plus soft gold. She sat beside a tall willow, held a hot cup of tea, plus ate a
> sweet cake. […]

The checker reports `forbidden_letter`, found `n` at offset 86, and a score of 0.997. The
headline counts it as a fail: the rule was not met. One letter in 322 is easy to miss when a
person or another model reads for quality; a checker never misses it, and it grades the same
answer the same way every time.

## Results (protocol 2)

Mean strict pass@1 over the five headline suites, with a 95% bootstrap interval; reasoning
`high` (qwen3.8, which has no `high`, at `medium`), seeds 1-3, at most 32000 output tokens per
answer (thinking included). English is headline set "5", German headline set "1". The two
languages are separate measurements and no score combines them: the last column is only the
sort key (the mean of the two headlines), which also orders the charts.

| Model | English | German | Order (mean of both) |
|---|---|---|---|
| gemini-3.1-flash-lite | 0.906 (0.882-0.929) | 0.887 (0.859-0.913) | 0.897 |
| inkling-2-mini:latest (local, Ollama) | 0.883 (0.856-0.910) | 0.854 (0.824-0.884) | 0.869 |
| mistral-5-0-flash | 0.812 (0.782-0.843) | 0.700 (0.664-0.736) | 0.756 |
| hf.co/unsloth/flint-v1.1-GGUF:UD-Q4_K_XL (local, Ollama) | 0.805 (0.773-0.838) | 0.696 (0.657-0.734) | 0.751 |
| mistral-5-0-nano | 0.753 (0.720-0.786) | 0.740 (0.705-0.774) | 0.747 |
| muse-glimmer-1.5:30b-text (Ollama) | 0.640 (0.600-0.679) | 0.464 (0.422-0.506) | 0.552 |
| claude-sonnet-5-5 | 0.434 (0.398-0.469) | 0.543 (0.504-0.581) | 0.488 |
| gpt-oss:20b (local, Ollama) | 0.500 (0.461-0.540) | 0.375 (0.335-0.416) | 0.437 |
| qwen3.8:27b (local, Ollama; reasoning `medium`) | 0.427 (0.390-0.463) | 0.344 (0.307-0.381) | 0.385 |
| claude-haiku-5-5 | 0.251 (0.221-0.281) | 0.391 (0.353-0.430) | 0.321 |
| qwen4:35b-a3b (local, Ollama) | 0.172 (0.147-0.197) | 0.239 (0.209-0.270) | 0.206 |
| gpt-6-luna | 0.197 (0.174-0.220) | 0.210 (0.181-0.239) | 0.203 |
| mistral-small-2603 | 0.230 (0.200-0.260) | 0.110 (0.087-0.135) | 0.170 |
| gemma4:e4b-it-q4_K_M (local, Ollama) | 0.082 (0.064-0.101) | 0.094 (0.070-0.118) | 0.088 |

Where the models break, suite by suite:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/suites-dark.svg">
  <img alt="Strict pass@1 per model and suite, English and German" src="docs/img/suites-light.svg">
</picture>

And how attention holds as the text gets longer: the same two forbidden letters at 75, 150,
300 and 600 words.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/lipogram-length-dark.svg">
  <img alt="Lipograms at length: strict pass rate by target word count" src="docs/img/lipogram-length-light.svg">
</picture>

What became of each answer: every answer has exactly one outcome, and the blue Pass segment is
the headline.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/outcomes-dark.svg">
  <img alt="Share of each outcome per model, English and German: pass, rule broken, length missed, no usable answer, truncated, call failed, refused" src="docs/img/outcomes-light.svg">
</picture>

Most low scores are rules broken in answers that were given, mostly a forbidden letter: Sonnet,
GPT-6 Luna and Gemma 4 lose almost nothing to anything else; Haiku also loses 7-11 points to the
token budget, and Mistral Small 4 12 points of German to unusable answers. Three models lose most of their gap elsewhere: Qwen 3.8 gives no usable answer to about half the
prompts (and those are mostly the hardest suites'), gpt-oss runs out of its 32000 tokens on about
a third and Ollama stops another tenth, and Qwen4 runs out of tokens on a fifth to a third.
Muse Glimmer 1.5 runs out of tokens on a fifth of its English and over a third of its German
answers, and Flint misses a stated length in 11-16% of them. The
tables are in the dataset card and `denckring-bench analyse` prints them; the
[technical report](docs/report.md) discusses them. The two strongest models are close to the
ceiling: the headline is near saturation for them.
Per-suite intervals, the protocol and how to reproduce every cell are in the
[dataset card](https://huggingface.co/datasets/dsenzel/denckring-bench-results).

### Why the Claude models trail (hypotheses)

These are readings of the published answers, not established causes.

- **Small slips under letter bans.** Most of the gap sits in the lipogram and vigilance suites,
  which forbid letters (English lipograms: Sonnet 0.16, Haiku 0.04, Gemini 3.1 Flash-Lite
  0.99). The failures are mostly near misses: 397 of Sonnet's failed answers still score 0.99
  or more, against 34 of Gemini's. A model that reads word pieces rather than letters writes a
  fluent "pink" or "and" without seeing the *n*.
- **Sonnet stops thinking early.** At reasoning `high`, Sonnet chooses how long to think, and
  its median answer uses about 4,200 thinking tokens against Gemini's 12,700. Only 6 of its 1,092
  answers reach the token limit, so the budget does not stop it. In an off-protocol diagnostic at
  effort `max` (spec, D17), its pass rate on the same English lipogram prompts rose from 0.14 to 0.47, and every
  answer that finished within the budget passed (26 of 26). The ones that failed had run out of
  tokens.
- **Haiku runs out of room.** 94 of Haiku's 1,092 answers (8.6%) hit the 32,000-token limit
  while still thinking, 89 of them with no text at all; that alone costs about eight points. Its
  English lipogram failures are seldom near misses: 113 of the 176 that break the letter ban
  contain five or more forbidden letters.
- **Refusals are not the reason.** Seven of the 2,184 Claude answers were stopped by Anthropic's
  safety filter (`stop_reason` `refusal`, category `bio`) while the model was still thinking, all
  on harmless letter-constraint prompts. That costs well under a point.
- **Strict scoring magnifies the gap.** Strict pass@1 fails an answer for a single forbidden
  letter in 600 words, which is the point of the benchmark, but a per-letter score would put the
  Claude models much closer to the leaders.
- **Open: German is easier for Claude.** Sonnet passes 0.61 of German vigilance against 0.32 in
  English, and Haiku 0.53 against 0.14; Gemini scores the same in both. Neither the choice of
  forbidden letters per language nor anything else explains this yet.

### Beside other benchmarks

Published scores of the same models, read from Artificial Analysis on 2026-12-22, set beside the
headlines and never combined with them (`denckring-bench analyse DATASET --external
docs/report/artificial-analysis-2026-12-22.toml`). Only models with a published value are listed.

| Model | English | German | AA Intelligence Index v5.1 | IFBench |
|---|---|---|---|---|
| gemini-3.1-flash-lite | 0.906 | 0.887 | - | 77.2* |
| inkling-2-mini | 0.883 | 0.854 | 19* | - |
| mistral-5-0-flash | 0.812 | 0.700 | 37 (Max)* | - |
| mistral-5-0-nano | 0.753 | 0.740 | 33 (Max)* | - |
| claude-sonnet-5-5 | 0.434 | 0.543 | 38 (High) | - |
| gpt-oss:20b | 0.500 | 0.375 | - | 65.1 (High) |
| claude-haiku-5-5 | 0.251 | 0.391 | 26 (High) | - |
| qwen4:35b-a3b | 0.172 | 0.239 | 24 (Xhigh)* | - |
| gpt-6-luna | 0.197 | 0.210 | 19 (High) | - |
| mistral-small-2603 | 0.230 | 0.110 | - | 48.2 (Reasoning)* |
| gemma4:e4b | 0.082 | 0.094 | - | 44.2 (Reasoning)* |

`*`: not at the reasoning level the bench ran, or the source names no level.

General ability does not predict the score here: Inkling 2 Mini has GPT-6 Luna's index (19) and
more than four times its score, and the two Mistral 5 models score well above Sonnet with no
higher an index. The four models with an IFBench value come out in the same order here. Both are
observations on a handful of models, not correlations; the
[technical report](docs/report.md#5-beside-a-general-ability-index) has the details.

## What it measures

The headline is the mean strict pass@1 over five suites. Strict means the answer passes the
checker and every stated length rule.

| Suite | What the model must do |
|---|---|
| `constraints-hard` | One rule from denckring's catalogue at its hardest drawn settings, for example a univocalic, a letter bank, a tautogram or an acrostic. Rows where the model chooses the length need at least 300 words. |
| `lipograms` | Write at least 150 words without 1, 2, 3 or 4 common letters (from *etaoinshr*). |
| `lipograms-length` | Avoid the same two letters at 75, 150, 300 and 600 words: how fast does attention slip with length? |
| `chronogram` | Write 100 or 150 words whose Roman-numeral letters (i, v, x, l, c, d, m), added up, give a drawn year. |
| `vigilance` | The whole-alphabet letter rules (univocalic, bivocalic, letter bank, prisoner's constraint, tautogram at 150 words; serial lipogram) held at length. |

Every instance is minted from a seed and proven satisfiable when it is drawn: the bench builds
a witness answer that passes, so a failure is the model's, not an impossible task. All five
suites also exist in German (`--lang de`). More suites (transforms, multi-turn, telestich
against acrostic, composed rules) are in the [usage reference](docs/usage.md).

## What it is not

- **Not a poetry benchmark.** Some checkers are deliberate approximations: `limerick` checks
  rhyme and not metre, and `alexandrine` counts syllables without locating the caesura. They
  are fine rules to follow and worthless as measures of poetic quality. This measures
  instruction-following under a formal rule.
- **Not a test of the checkers.** Whether the checkers are right is `denckring eval`'s
  question. This bench takes their answer as its premise. A small human audit of real answers
  agreed with the checker's verdict in 28 of 29 judged cases (spec D19, R201).
- **Not a leaderboard.** The published results record what was measured, under which
  protocol, and how to reproduce it. There is no submission service.

## Install

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Clone this repository,
then:

```bash
uv sync
uv run denckring-bench version
```

`denckring` comes from PyPI at the exact version pinned in `pyproject.toml`.

## Quick start

**1. See it work offline.** A fake model answers with each instance's witness, so every
answer passes. No network, no cost:

```bash
uv run denckring-bench run --fake --seed 1 --suite lipograms
```

**2. Grade answers from your own harness.** `frozen/v1/` holds the headline suites' instances
for seeds 1-3, in English and German, as JSONL. Each line is one unit carrying its `unit_key`
and the exact `prompt`. Send each prompt to your model as one single-turn user message and
write one line per unit:

```json
{"unit_key": "cd38e8df67456e4d", "answer": "the model's raw reply"}
```

Then grade:

```bash
uv run denckring-bench score frozen/v1/vigilance.jsonl answers.jsonl \
    --model-id my-model --out-dir scored/my-model-vigilance
uv run denckring-bench report scored/my-model-vigilance/*.json
```

Results graded this way are marked off-protocol because the bench did not make the calls, so
they never count toward the headline. Use one answers file per frozen file. Details are under
[Scoring answers from your own harness](docs/usage.md#scoring-answers-from-your-own-harness).

**3. Run a model directly.** A local model through [Ollama](https://ollama.com) costs nothing:

```bash
uv run denckring-bench run --backend ollama --model gpt-oss:20b --seed 1 --suite chronogram
```

The `anthropic` (the default), `openai`, `gemini` and `mistral` backends call paid APIs and
**spend money**. Each reads its key from the environment, for example `ANTHROPIC_API_KEY`.
`--reasoning off|low|medium|high` is one scale across backends. A run writes a JSON result
(manifest plus every answer and verdict) to `runs/`, and `report` pools a model's seeds per
suite:

```bash
uv run denckring-bench report runs/*.json
```

## Comparing results

A result's manifest records everything that defines its suite, including the bench and
denckring versions, every template version and each checker's version. `report` prints a
**fingerprint** of that definition. Compare two models' numbers only under the same
fingerprint: `report --compare A B` does it pairwise and refuses suites whose fingerprints
differ. The frozen sets are versioned, and a published `frozen/vN/` is never rewritten.

## Documentation

- [Usage reference](docs/usage.md): every command, flag and suite, with versions and
  comparability.
- [Design spec](docs/specs/2026-09-07-constraints-benchmark-design.md): the binding design and
  every ruling.
- [Roadmap](docs/roadmap.md): what is done, what comes next and the decisions still open.
- [Contributing](CONTRIBUTING.md): the gate, the toolchain and the rules a change must keep.

## Citing

GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff). For the results,
cite the [dataset](https://huggingface.co/datasets/dsenzel/denckring-bench-results); its card
has a BibTeX entry.

## Licence

Code: Apache-2.0 (see [LICENSE](LICENSE)). Results dataset: CC-BY-4.0. German word frequencies
come from the Leipzig Corpora Collection (Universität Leipzig, CC BY), through denckring's
`de-frequency` extra.
