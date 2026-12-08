# denckring-bench

Can a language model write text that obeys a formal rule? Rules like: never use the letter
*e*, use *a* as the only vowel, make the Roman-numeral letters add up to 1847. denckring-bench
asks a model for such texts and grades every answer with the deterministic checkers of
[denckring](https://pypi.org/project/denckring/), a library of constrained-writing procedures.
No model judges another model, and the same answer always gets the same verdict.

Results for eight models under the run protocol 2 are published as a dataset, with every
answer, its verdict and the raw result files:
[dsenzel/denckring-bench-results](https://huggingface.co/datasets/dsenzel/denckring-bench-results)
(CC-BY-4.0; spec D21).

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

## Results (protocol 2)

Mean strict pass@1 over the five headline suites, with a 95% bootstrap interval; reasoning
`high`, seeds 1-3, at most 32000 output tokens per answer (thinking included). English is
headline set "5", German headline set "1". The two languages are separate measurements and are
never averaged.

| Model | English | German |
|---|---|---|
| gemini-3.1-flash-lite | 0.906 (0.882-0.929) | 0.887 (0.859-0.913) |
| inkling-2-mini:latest (local, Ollama) | 0.883 (0.856-0.910) | 0.854 (0.824-0.884) |
| gpt-oss:20b (local, Ollama) | 0.500 (0.461-0.540) | 0.375 (0.335-0.416) |
| claude-sonnet-5-5 | 0.434 (0.398-0.469) | 0.543 (0.504-0.581) |
| claude-haiku-5-5 | 0.251 (0.221-0.281) | 0.391 (0.353-0.430) |
| mistral-small-2603 | 0.230 (0.200-0.260) | 0.110 (0.087-0.135) |
| gpt-6-luna | 0.197 (0.174-0.220) | 0.210 (0.181-0.239) |
| gemma4:e4b-it-q4_K_M (local, Ollama) | 0.082 (0.064-0.101) | 0.094 (0.070-0.118) |

Per-suite numbers, the protocol and how to reproduce every cell are in the dataset card. The
32000-token budget binds some models (gpt-oss cuts off about a third of its answers), and the
two strongest models are close to the ceiling: the headline is near saturation for them.

## What it is not

- **Not a poetry benchmark.** Some checkers are deliberate approximations: `limerick` checks
  rhyme and not metre, and `alexandrine` counts syllables without locating the caesura. They
  are fine rules to follow and worthless as measures of poetic quality. This measures
  instruction-following under a formal rule.
- **Not a test of the checkers.** Whether the checkers are right is `denckring eval`'s
  question. This bench takes their answer as its premise. A small human audit of real answers
  agreed with the checker's verdict in 28 of 29 judged cases (spec D19, R201).
- **Not a leaderboard.** The published results record what was measured, under which
  protocol, and how to reproduce it; they are not a ranking service.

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

## Licence

Apache-2.0 (see [LICENSE](LICENSE)). German word frequencies come from the Leipzig Corpora
Collection (Universität Leipzig, CC BY), through denckring's `de-frequency` extra.
