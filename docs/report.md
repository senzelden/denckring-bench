# denckring-bench: can a language model obey a letter-level rule?

*Technical report, 2026-12-22, results updated 2026-12-31. Bench 0.1.0, protocol 2, English headline set "5", German
headline set "1". Author: senzelden.*

## Summary

denckring-bench asks language models for texts under formal writing rules (lipograms,
univocalics, letter banks, acrostics, chronograms) and grades every answer with the deterministic
checkers of the [denckring](https://pypi.org/project/denckring/) library. No model judges another
model, and the same answer always gets the same verdict. Fourteen models were run under one
protocol on five headline suites, in English and in German: 15,288 answers, all published
with their verdicts and the raw result files as the dataset
[dsenzel/denckring-bench-results](https://huggingface.co/datasets/dsenzel/denckring-bench-results).

The headline (mean strict pass@1 over the five suites) spreads from 0.08 to 0.91. Two small,
cheap models lead: Gemini 3.1 Flash-Lite (0.906 English, 0.887 German) and Inkling 2 Mini
(0.883, 0.854). Claude Sonnet 5.5 scores 0.434 and 0.543. An analysis of every answer's outcome
shows that most low scores are rules broken in answers that were given, mostly a single
forbidden letter, while three models (Qwen 3.8, gpt-oss 20b, Qwen4) lose much of their score to
empty answers, the token budget or server stops. Beside Artificial Analysis's Intelligence Index,
the ranking is visibly different: Inkling 2 Mini and GPT-6 Luna share an index of 19 and score
0.88 and 0.20 here. The bench measures something narrower than general ability, and the evidence
for what exactly is still thin (see Limits).

## 1. Why letter-level rules

A rule such as "never use the letter *n*" is trivial to check and hard to follow: a model writes
in word pieces, not letters, and a fluent "pink" or "and" carries an *n* the model does not see.
That makes such rules a clean probe of exact instruction-following, with three properties most
instruction benchmarks lack:

- **Exact grading.** A checker counts letters; there is no rubric and no judge model. The
  verdict is reproducible to the byte.
- **Fresh instances.** Every instance is minted from a seed (the forbidden letters, the year of
  a chronogram, the length), so a model cannot have seen the exact task.
- **Satisfiable by construction.** The bench builds a witness answer that passes each instance
  when it is drawn, so a failure is the model's and never an impossible task.

## 2. What is measured

The headline is the equal-weight mean of strict pass@1 over five suites. Strict means the answer
passes the checker and every stated length rule.

| Suite | What the model must do | Units per model and seed set (en / de) |
|---|---|---|
| `constraints-hard` | One rule from denckring's catalogue at its hardest drawn settings (univocalic, letter bank, tautogram, acrostic, ...); free-length rows need at least 300 words | 132 / 96 |
| `lipograms` | At least 150 words without 1, 2, 3 or 4 common letters | 108 / 108 |
| `lipograms-length` | The same two forbidden letters at 75, 150, 300 and 600 words | 108 / 108 |
| `chronogram` | 100 or 150 words whose Roman-numeral letters add up to a drawn year | 108 / 108 |
| `vigilance` | Whole-alphabet letter rules held at length | 108 / 108 |

The suites were chosen by a criterion, not by hand (spec D13, R157): a suite enters a headline
set only if it separates the reference models and sits at neither floor nor ceiling. The German
suites have their own text, reviewed by a fluent speaker, their own checkers' folds (ä counts as
a, and so on) and their own headline set; the two languages are never averaged into one score.

**Protocol 2** (spec D14, D15): seeds 1-3, at most 32000 output tokens per answer, thinking
included; reasoning at `high` for every model that has it (Qwen 3.8 has no `high` and runs at
`medium`); Ollama replies streamed. A run counts only if it complies, ran on a clean checkout, and
pools at the suite fingerprint the headline set records. The headline's interval is a 95%
bootstrap over units; each suite's is a 95% Wilson interval.

## 3. Results

| Model | English | German |
|---|---|---|
| gemini-3.1-flash-lite | 0.906 (0.882-0.929) | 0.887 (0.859-0.913) |
| inkling-2-mini (local, Ollama) | 0.883 (0.856-0.910) | 0.854 (0.824-0.884) |
| mistral-5-0-flash | 0.812 (0.782-0.843) | 0.700 (0.664-0.736) |
| flint-v1.1 UD-Q4_K_XL (local) | 0.805 (0.773-0.838) | 0.696 (0.657-0.734) |
| mistral-5-0-nano | 0.753 (0.720-0.786) | 0.740 (0.705-0.774) |
| muse-glimmer-1.5:30b-text (Ollama) | 0.640 (0.600-0.679) | 0.464 (0.422-0.506) |
| claude-sonnet-5-5 | 0.434 (0.398-0.469) | 0.543 (0.504-0.581) |
| gpt-oss:20b (local) | 0.500 (0.461-0.540) | 0.375 (0.335-0.416) |
| qwen3.8:27b (local, `medium`) | 0.427 (0.390-0.463) | 0.344 (0.307-0.381) |
| claude-haiku-5-5 | 0.251 (0.221-0.281) | 0.391 (0.353-0.430) |
| qwen4:35b-a3b (local) | 0.172 (0.147-0.197) | 0.239 (0.209-0.270) |
| gpt-6-luna | 0.197 (0.174-0.220) | 0.210 (0.181-0.239) |
| mistral-small-2603 | 0.230 (0.200-0.260) | 0.110 (0.087-0.135) |
| gemma4:e4b (local) | 0.082 (0.064-0.101) | 0.094 (0.070-0.118) |

![Headline per model and language](img/headline-light.svg)

The suites differ sharply. `constraints-hard` is the easiest (every model passes at least 0.29
of it), the chronogram the most separating: the four leaders and Flint pass 0.78-0.95, Glimmer passes
0.78 in English and 0.44 in German, Sonnet 0.65-0.67, every other model 0.34 or less, and five
pass under 0.11. The letter bans
(`lipograms`, `lipograms-length`) carry most of the gap between the leaders and the Claude
models: Sonnet passes 0.16 of the English lipograms, Gemini 0.99.

![Strict pass@1 per model and suite](img/suites-light.svg)

Length costs every model. Pooled over all fourteen models, the share of strict passes on the
length ladder falls from 0.59 at 75 words to 0.47, 0.32 and 0.17 at 150, 300 and 600 words in
English, and from 0.53 to 0.16 in German.

![Lipograms at length](img/lipogram-length-light.svg)

## 4. What became of each answer

A headline mixes two things: how often a model breaks a rule, and how often it fails to deliver
an answer at all. The outcome breakdown (spec R216) separates them. Each answer gets exactly one
outcome, the first that matches: a strict pass, refused, the call failed, cut off at the token
budget, no usable answer, a checker pass that missed a stated length, otherwise a broken rule.
Shares are averaged over the suites with the headline's weights, so the Pass share is the
headline. `denckring-bench analyse DATASET` prints these tables; the dataset card carries them.

![Outcomes per model and language](img/outcomes-light.svg)

English shares (German in the card):

| Model | Pass | Rule broken | Length missed | No usable answer | Truncated | Call failed | Refused |
|---|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite | 0.906 | 0.078 | 0.014 | 0.000 | 0.002 | 0.000 | 0.000 |
| inkling-2-mini | 0.883 | 0.058 | 0.006 | 0.004 | 0.038 | 0.011 | 0.000 |
| mistral-5-0-flash | 0.812 | 0.172 | 0.002 | 0.002 | 0.013 | 0.000 | 0.000 |
| flint-v1.1 | 0.805 | 0.046 | 0.105 | 0.010 | 0.034 | 0.000 | 0.000 |
| mistral-5-0-nano | 0.753 | 0.225 | 0.005 | 0.000 | 0.017 | 0.000 | 0.000 |
| muse-glimmer-1.5:30b-text | 0.640 | 0.174 | 0.000 | 0.000 | 0.186 | 0.000 | 0.000 |
| claude-sonnet-5-5 | 0.434 | 0.552 | 0.000 | 0.013 | 0.000 | 0.000 | 0.002 |
| gpt-oss:20b | 0.500 | 0.070 | 0.020 | 0.000 | 0.313 | 0.097 | 0.000 |
| qwen3.8:27b | 0.427 | 0.043 | 0.002 | 0.519 | 0.006 | 0.003 | 0.000 |
| claude-haiku-5-5 | 0.251 | 0.673 | 0.002 | 0.000 | 0.065 | 0.000 | 0.009 |
| qwen4:35b-a3b | 0.172 | 0.601 | 0.000 | 0.002 | 0.225 | 0.000 | 0.000 |
| gpt-6-luna | 0.197 | 0.798 | 0.000 | 0.003 | 0.000 | 0.002 | 0.000 |
| mistral-small-2603 | 0.230 | 0.657 | 0.061 | 0.022 | 0.030 | 0.000 | 0.000 |
| gemma4:e4b | 0.082 | 0.908 | 0.010 | 0.000 | 0.000 | 0.000 | 0.000 |

What this shows:

- **For most models the score is the rule.** Sonnet, GPT-6 Luna and Gemma 4 lose almost nothing
  to anything but broken rules, and the most broken rule is a forbidden letter for every model
  (in 42-87% of each model's broken answers). Their low scores are not a serving artefact.
- **Qwen 3.8 mostly does not answer.** It gives no usable answer to 52% of the English and 62%
  of the German prompts: the model stops inside its thinking and returns no text. Of the
  answers it does give, it passes 0.91, but the empty ones fall mostly on the hardest suites (95
  of 108 English chronograms), so that rate flatters it; it is not evidence that Qwen 3.8 is as
  good as the leaders.
- **gpt-oss runs out of room.** 31% (English) and 35% (German) of its answers hit the 32000-token
  budget, and another 10-13% failed as calls, mostly Ollama stopping before the final chunk. Its answers that were graded
  pass 0.85 and 0.71. Its score measures the protocol's budget as much as the model.
- **Qwen4 both breaks rules and truncates.** 22% and 36% truncated, and 60% and 39% broken
  rules: unlike Qwen 3.8, more room would not make it a leader.
- **Glimmer and Flint lose in different places.** Muse Glimmer 1.5 truncates 19% (English) and
  37% (German) of its answers and passes 0.79 and 0.75 of those graded, so the budget, not the
  rule, separates it from the leaders. Flint seldom breaks a rule (5% and 6%) but misses a stated
  length in 11% and 16%: its answers are often too short.
- **Haiku loses a little to the budget.** 7% and 11% truncated, against 0% and 1% for Sonnet.
- **Refusals do not matter.** No model has more than 0.009.

## 5. Beside a general-ability index

Does the bench only measure how capable a model is? The Artificial Analysis Intelligence Index
v5.1 was read for each model on 2026-12-22 (`docs/report/artificial-analysis-2026-12-22.toml`;
`analyse --external` prints it beside the headlines). IFBench, an instruction-following
benchmark, was meant as the second comparison, but it is no longer part of the index and the
pages show it only for four older models.

| Model | English | German | AA index v5.1 | IFBench |
|---|---|---|---|---|
| gemini-3.1-flash-lite | 0.906 | 0.887 | - | 77.2* |
| inkling-2-mini | 0.883 | 0.854 | 19* | - |
| mistral-5-0-flash | 0.812 | 0.700 | 37 (Max)* | - |
| flint-v1.1 | 0.805 | 0.696 | - | - |
| mistral-5-0-nano | 0.753 | 0.740 | 33 (Max)* | - |
| muse-glimmer-1.5:30b-text | 0.640 | 0.464 | - | - |
| claude-sonnet-5-5 | 0.434 | 0.543 | 38 (High) | - |
| gpt-oss:20b | 0.500 | 0.375 | - | 65.1 (High) |
| qwen3.8:27b | 0.427 | 0.344 | - | - |
| claude-haiku-5-5 | 0.251 | 0.391 | 26 (High) | - |
| qwen4:35b-a3b | 0.172 | 0.239 | 24 (Xhigh)* | - |
| gpt-6-luna | 0.197 | 0.210 | 19 (High) | - |
| mistral-small-2603 | 0.230 | 0.110 | - | 48.2 (Reasoning)* |
| gemma4:e4b | 0.082 | 0.094 | - | 44.2 (Reasoning)* |

`*`: not at the reasoning level the bench ran, or the page names no level.

Only three models have an index value at the bench's own level (Sonnet 38, Haiku 26, Luna 19),
and they come out in the same order here. Beyond them the two rankings part: Inkling 2 Mini has
Luna's index and more than four times its score, and the two Mistral 5 models, whose index (at Max)
is no higher than Sonnet's (at High), score well above it here. With this few matched points no
correlation is computed (R216); the honest reading is that a model's general standing does not
predict its score here, which is what a narrow benchmark should show, not yet proof of what it
measures instead.

The four models with an IFBench value (Gemini 3.1 Flash-Lite 77.2, gpt-oss 65.1, Mistral Small 4
48.2, Gemma 4 44.2) come out in the same order here, in both languages (English 0.906, 0.500,
0.230, 0.082). That fits the bench measuring instruction following more than general ability, but
four models are no evidence of a correlation, and three of the four values are at another
reasoning level than the bench ran.

## 6. Are the checkers right?

The bench takes the checkers' verdicts as its premise, so their correctness bounds every number
above.

- denckring validates its checkers against 532 golden cases; about 12.5% of them come from
  outside the project, the rest are the author's.
- A human audit of real model answers (spec D19, R201) read 35 verdicts and scored 32: the reader
  agreed with the checker on 28 of 29 judged cases, three were unsure. The one disagreement
  (supervocalic asks for letters that need not form a real word) was closed by rewording the
  prompt (R202).
- Every rule the checkers can report maps to a failure class (`failure_classes.toml`), and the
  bench's guards hold each prompt template to what its checker counts, so a prompt cannot ask
  for something the checker does not check.

## 7. Limits

- **The task is narrow.** Letter-level constraints probe exact control over spelling, which a
  model's tokenizer makes hard. A critic can fairly say this measures a tokenizer artefact more
  than instruction-following in general; section 5 shows the scores do not follow general
  ability, but nothing yet shows they follow any other instruction-following measure.
- **Serving shapes some scores.** For gpt-oss, Qwen 3.8, Qwen4 and Muse Glimmer the protocol's 32000-token
  budget, Ollama and the quantised weights are part of the number (section 4). A different
  budget is a different measurement.
- **Reasoning levels are the providers' own.** `high` maps to one setting per provider, and
  Qwen 3.8 runs at `medium`. Levels are not comparable across providers.
- **Near saturation at the top.** Gemini passes 0.99 of the lipograms, and both leaders pass
  0.78 or more of every suite; the headline will stop separating the strongest models soon. A harder tier is
  planned as a new headline version.
- **Sample size.** About 96-132 units per suite, model and language. Differences of a few
  points between neighbouring models are inside the intervals; `report --compare` gives paired
  tests for any two models.
- **Coverage.** No top-tier model of Anthropic, OpenAI or Google is in the matrix yet; the
  table is about small and mid-size models.
- **The audit is small.** 32 scored verdicts by one reader, no human baseline for the tasks.
- **Model versions drift.** API models change behind a name; each run records the provider's
  model id and, for Ollama, the weights' digest.

## 8. Reproduce

Every number in sections 3-5 comes from the published dataset:

```bash
hf download dsenzel/denckring-bench-results --repo-type dataset --local-dir results
git clone https://github.com/senzelden/denckring-bench && cd denckring-bench && uv sync
uv run denckring-bench report ../results/raw/*.json          # headlines and intervals
uv run denckring-bench analyse ../results \
    --external docs/report/artificial-analysis-2026-12-22.toml  # sections 4 and 5
uv run denckring-bench charts ../results --out /tmp/charts     # the figures
```

To grade another model on the same instances, `frozen/v1/` holds them and `denckring-bench
score` grades answers from any harness (results so graded are off-protocol). The design, every
ruling cited here (R-numbers) and the validation runs are in
[the spec](specs/2026-09-07-constraints-benchmark-design.md).

## Citation

```bibtex
@misc{denckring_bench,
  author = {senzelden},
  title = {denckring-bench: can a language model obey a letter-level rule?},
  year = {2026},
  howpublished = {\url{https://github.com/senzelden/denckring-bench}}
}
```
