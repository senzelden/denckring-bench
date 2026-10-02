# denckring-bench

An LLM constraints benchmark built on the [denckring](https://pypi.org/project/denckring/) checkers. The design lives in
`docs/specs/2026-09-07-constraints-benchmark-design.md`; its "Phase 1" section says what is built
and measured.

## Install

`denckring[en]` comes from PyPI at the version pinned in `pyproject.toml`; no sibling checkout is
needed.

```bash
uv sync
uv run denckring-bench version
```

The prompt templates are the bench's own (`src/denckring_bench/data/prompts.en.toml`), so a
recorded run's prompts are reproduced by this repository at the commit whose
`PROMPT_TEMPLATE_VERSION` its manifest records. A manifest whose `upstream_source` is set was
made against a `denckring` checkout; check that checkout out at `upstream_source.git_head` to
reproduce it.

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
uv run denckring-bench run --backend ollama --model gemma4:e4b-it-q4_K_M --think --seed 1
                                                             # local: a model Ollama serves
```

A live run calls the Anthropic API once per instance (`ANTHROPIC_API_KEY`, via direnv), streaming
each request so any `--max-tokens` works. An API or connection error is recorded against its
instance; any other exception ends the run and keeps the journal. If
`denckring` is installed from a checkout rather than PyPI, it also needs
`--allow-unreleased-upstream`; the manifest then records that checkout's commit. Results are written to `runs/` unless `--out` is
given.

`--backend ollama` runs a model served by a local Ollama server (`--ollama-url`, default
`http://localhost:11434`) instead: each model's own sampling defaults, the instance's seed as
`options.seed`, `--max-tokens` as `num_predict` (thinking included) and `--num-ctx` (default
32768, at least `--max-tokens` + 1024 and at most the model's context length). `--think` turns
thinking on for a model that reports the capability. `--num-gpu N` sets the layers offloaded to
the GPU (unset: the model's own setting; apertus-8b's is 0, CPU only, so pass e.g. `--num-gpu
99`). `--effort` is Anthropic's only. The manifest records the server version, the model's
digest, family, size, quantisation and Modelfile `parameters` (its sampling defaults); check that
nothing else is loaded (`ollama ps`) before a run you mean to time.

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
