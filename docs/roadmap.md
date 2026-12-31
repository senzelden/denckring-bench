# Roadmap: from validation runs to a benchmark others can trust

**Status as of 2026-12-25.** Living document: update it when an item lands or a decision is
taken, and record decisions and results in the spec, which stays the binding authority
(`docs/specs/2026-09-07-constraints-benchmark-design.md`). Each workstream below becomes its own
dated plan in `docs/plans/` when work starts.

## Where things stand

`main` pins `denckring[en,de,de-frequency]==0.6.0` (D17 and the German set, D18, are merged);
headline "4" carries the protocol 1 runs over (R186), and headline "5" is the first protocol 2 set. Every validation run planned on 0.4.0 is done, paid
and local, and is recorded in the spec (D11 "Validation, paid", D12 "Validation, local on 0.4.0"
and "two more local models"). Raw results are in `runs/` (git-ignored; see "Operations").

pass@1, with pass@1 strict in brackets where it differs. Seed 1 throughout. Results are from
0.4.0 (0.3.1 where marked) and carry to 0.6.0 where `rescore` finds no move (R185).

| Suite (instances) | Sonnet 5.5 | Opus | gpt-oss 20b | gemma4 e4b | Teuken 7b |
|---|---|---|---|---|---|
| Single, easy (132) | 0.811¹ | — | 0.908 (0.902) | 0.580 | 0.116 (0.061) |
| Single, hard (132) | 0.815¹ | — | — | 0.282 | — |
| Compose 2 (132) | 0.770¹ | — | — | 0.462 | — |
| Compose 3 (132) | 0.791¹ | — | — | 0.432 | — |
| Transforms easy / hard (18) | refused² | — | — | 0.556 / 0.333 | — |
| Lipograms (100; Opus 40) | 0.194 (0.190) | 0.564 (0.550) | 0.545 (0.480) | 0 | 0 |
| Length ladder (20) | 0.150 | — | 0.417 (0.250) | 0 | 0 |
| Chronogram (10) | 0.700 | — | 0.571 (0.400) | 0 | 0 |
| Vigilance (18) | 0.167 | — | 0.667 (0.556) | 0.056 | 0 |
| Turns, conversations (5) | 0 | — | 0 | 0 | 0 |
| Positions (40) | 1.000 (0.325)² | — | 0.825 | 0.525 | 0 |

¹ On denckring 0.3.1; not comparable on the rows whose verdicts or prompts moved (spec D12).
² Anthropic API classifier refusals (`stop_reason` refusal): the score measures the classifier.

apertus-8b and sauerkraut-nemo-12b have results on 0.3.1 only.

**Local power runs (2026-10-09, spec D13 "Validation, local power runs").** gemma4 e4b and
gpt-oss 20b, seeds 1-3 pooled, about 108-132 units per suite. The criterion (R157) put
chronogram, single hard, lipograms, length ladder and vigilance into headline version "1"
(provisional): gemma4 0.071 (0.054-0.089), gpt-oss 0.483 (0.443-0.522). Single easy, compose 2/3
and positions v3 lack headroom; turns is at the floor. gpt-oss truncates often at `num_ctx` 32768
(length ladder 46 of 108), which bears on workstream 2's protocol.

**Sonnet power batch and headline v2 (2026-10-09, spec D13 "Validation, Sonnet power batch").**
Sonnet 5.5 on the five suites, seeds 1-3: single hard 0.727, lipograms 0.176, length ladder
0.269, vigilance 0.278, chronogram 0.667, refusal rate at most 0.037. The criterion keeps the same
five suites; headline version "2" (fixed, three reference models): gpt-oss 0.483 (0.443-0.522),
Sonnet 0.423 (0.387-0.459), gemma4 0.071 (0.054-0.089). Sonnet's positions v3 probe was still
refused 4 of 12 times (all at 60 letters).

**Run protocol and headline v3 (2026-10-11, spec D14).** Protocol "1": 32000 output tokens for
every model, effort high on Anthropic, think on and `num_ctx` 40960 on Ollama, Ollama streamed;
suites a provider refuses are excluded for it (R164). gemma4 and gpt-oss rerun under it, seeds
1-3: gpt-oss's truncations on the five suites fell from 95 to 24, its lipograms rose to 0.556, and
37 of its 108 chronogram calls were stopped by the Ollama server (counted as failures, reported
as "stopped by server", R166). The criterion keeps the same five suites; headline version "3"
(bound to protocol "1"): gpt-oss 0.527 (0.488-0.564), Sonnet 0.423 (0.387-0.459), gemma4 0.069
(0.052-0.087).

**Protocol 2 matrix and headline v5 (2026-11-26 to 2026-11-28, spec D17 "Validation, protocol 2
matrix and headline 5").** Six models at `high`, seeds 1-3, English and German, all at bench
`bf769cb`: Sonnet 5.5, Haiku 5.5, gpt-6-luna, Mistral Small 4, gemma4 e4b and gpt-oss 20b
(about $83 paid in all). The criterion on the English runs keeps the same five suites. Headline
version "5" (protocol "2", six reference models): gpt-oss 0.500 (0.461-0.540), Sonnet 0.434
(0.398-0.469), Haiku 0.251, Mistral Small 0.230, luna 0.197, gemma4 0.082. gpt-oss leads although
173 of its 564 answers are cut off at 32000 tokens. Codex (`gpt-6.1-sol` on the ChatGPT plan,
off protocol, graded with `score` on frozen/v1) leads on single hard, the length ladder and
chronogram, and trails gpt-oss on lipograms and vigilance. In German (all five `-de` suites
pass the criterion; German headline "1", D20 and R205, records them) the order changes: Sonnet
0.543, Haiku 0.391, gpt-oss 0.375 (185 of 528 answers cut off), luna 0.210, Mistral Small 0.110,
gemma4 0.094.

**Two more models (2026-12-03 to 2026-12-06, spec D20 "Validation, Gemini 3.1 Flash-Lite and
Inkling 2 Mini").** Same protocol, suites and seeds, at bench `4f1d8f7`. Neither set changes and
neither model is a reference model. Gemini 3.1 Flash-Lite ($22.68; 2.5 Flash-Lite is closed to
new keys) scores 0.906 (0.882-0.929) on headline "5" and 0.887 on German "1". Inkling 2 Mini,
local on Ollama 0.40.19, scores 0.883 (0.856-0.910) and 0.854. Both far ahead of every earlier
model, so the headline is near saturation for the newest small models (workstream 4).

**Four more models (2026-12-13 to 2026-12-21, spec D20 "Validation, Qwen 3.8, Qwen4, Mistral 5
Flash and Mistral 5 Nano").** Same protocol, suites and seeds. Headline "5" and German "1":
Mistral 5 Flash 0.812 and 0.700 ($6.15), Mistral 5 Nano 0.753 and 0.740 ($3.25), Qwen 3.8 at
`medium` (it has no `high`) 0.427 and 0.344, Qwen4 0.172 and 0.239, the last two local on Ollama
0.40.21. Qwen 3.8 leaves about half its answers empty (it stops thinking without answering);
Qwen4 breaks the letter constraints and truncates most chronograms. Mistral's
`finish_reason: "error"` is now retried (R214), and both Mistral matrices were rerun under it.

**Pilot: Flint v1.1 and Muse Glimmer 1.5 (2026-12-23 to 2026-12-25).** Both local on Ollama
0.40.25 at `high`, English, seed 1 only, the five headline suites, at bench `a582c41`.
Flint (`hf.co/unsloth/flint-v1.1-GGUF:UD-Q4_K_XL`) takes `off` and `high`. Muse Glimmer 1.5
needs a local Modelfile build, because Ollama 0.40.25 wires its prompt format only to
safetensors imports: `FROM` unsloth's UD-Q4_K_XL weights, plus `RENDERER glimmer-1.5` and
`PARSER glimmer`, as `muse-glimmer-1.5:30b-text`. Built that way it takes `low`, `medium` and
`high`. Both models reason even at `off`, which stops a run (R181).

Strict pass rates, seed 1, in the order constraints-hard, lipograms, length ladder, vigilance,
chronogram:
- Flint: 0.705, 0.944, 0.722, 0.861, 0.833. About 10,400 tokens per answer, 4 of 188 answers cut
  off, 3 h 09 min.
- Glimmer: 0.682, 0.667, 0.694, 0.444, 0.889. About 15,000 tokens per answer, 3 h 50 min a
  suite on average.

29 of Glimmer's 188 answers use the whole 32000-token budget and return nothing, most of them in
vigilance (13 of 36) and constraints-hard (11 of 44). That bears on the parked 64000-token
question. The Glimmer full run (seeds 2-3, German) followed on a rented GPU (below).

**Flint full run (2026-12-27 to 2026-12-29).** Seeds 2-3 in English and seeds 1-3 in German, in
two night windows at bench `9118e64`. The five pilot runs were re-scored at that commit
(`rescore`, R185: nothing moved), so all 30 runs pool. Headline "5" 0.805 (0.773-0.838), German
"1" 0.696 (0.657-0.734): close behind Mistral 5 Flash (0.812, 0.700) and ahead of every other
local model except Inkling. English per suite: constraints-hard 0.795, lipograms 0.926, length
ladder 0.704, vigilance 0.815, chronogram 0.787. German: 0.646, 0.704, 0.565, 0.694, 0.870.
Wall clock 19 h 42 min for the 30 runs.

**Glimmer full run (2026-12-30 to 2026-12-31).** Seeds 2-3 in English and seeds 1-3 in German at
bench `9118e64`, on a rented RTX PRO 6000 (Hugging Face Jobs, Ollama 0.40.25, eight suites at
once with `OLLAMA_NUM_PARALLEL=8`). The pinned Hub GGUF was built into the same Ollama model as the
local one (digest `9df6736b463a`), so the manifests match and the pilot's English seed-1 runs,
re-scored at `9118e64` (R185: nothing moved), pool with them. English chronogram seed 2 is the
single-stream speed test. Headline "5" 0.640 (0.600-0.679), German "1" 0.464 (0.422-0.506): below
Mistral 5 Nano and ahead of gpt-oss in English; in German below Sonnet 5.5 and ahead of Haiku.
English per suite: constraints-hard 0.652, lipograms 0.648, length ladder 0.602, vigilance 0.519,
chronogram 0.778. German: 0.646, 0.343, 0.472, 0.417, 0.444. 300 of the 1092 answers use the whole
32000-token budget (106 of 564 in English, 194 of 528 in German; German chronogram 57 of 108), so
much of the gap is the budget, which bears on the parked 64000-token question. Fourteen and a half
hours on the GPU, about $40, plus about $10 of set-up and speed tests.

Findings worth carrying forward, all on one seed and so provisional:
- Single-row tasks saturate for strong models (0.8–0.9); the separating suites are lipograms,
  the length ladder and vigilance. Turns is at the floor for every model.
- One forbidden letter is harder than several (gpt-oss 0 of 25 at size 1 against 0.90 at size
  4; Sonnet 0.08 against 0.375). Untested beyond one seed.
- Acrostics beat telestichs on every local model that scores (gemma4 p 0.0034, gpt-oss p 0.0156):
  a tokenisation gap.
- gpt-oss is level with Sonnet and Opus on letter avoidance, and loses its long answers to the
  context window (8 of 20 length-ladder answers truncated).

## Decisions taken (the user's, 2026-10-09)

1. **A public tool first, without model results** (reversed for the protocol 2 results on
   2026-12-08, spec D21). Code, suites and frozen instances are released so others can run the
   bench; the spec's "Not a leaderboard" stands, and publishing numbers
   about named models stays a separate, later decision. Workstreams 5 (checker evidence), 6
   (frozen instances; no held-out split yet) and 7 (release) apply; the checker audit comes
   before any release.
2. **The full model matrix.** Anthropic (Opus on the headline suites), at least one OpenAI and
   one Google model, and strong open-weight models. Each provider gets a backend and a key in
   `pass`; every paid run still needs the user's yes.
3. **Refused suites are excluded per provider.** Positions stays as v3 and is reported as not run
   on a provider that refuses it (as transforms already are, R155); no 40-letter variant.
4. **German before the first release.** A German template set with its guards, suites and runs
   lands before anything is published.

## Next, from 2026-10-15 (the user's decisions)

`denckring` 0.6.0 is the new pin. In order:
1. **Spec D17 (R182-R187), done 2026-10-15:** bump to 0.6.0; fingerprints on per-row checker versions instead of
   package versions; `rescore` re-checks the stored headline runs, and if no verdict moves,
   headline "4" carries them over without reruns (the first protocol 2 set becomes "5").
2. **Grow the small suites** (workstream 1) with local reruns, and in parallel **the German
   template set** (decision 4). The German set was built on 2026-10-17 on branch `german` (spec
   D18, R188-R195). It has the five headline suites in German, with guards, snapshots and fake
   end-to-end runs. Transforms, turns, positions and composition are refused in German. The user's
   fluent review approved the German text on 2026-11-01. The local German power runs are done
   (2026-10-19, spec D18 "Validation, German power runs"): `--criterion` admits all five German
   suites, with gemma4 0.094 and gpt-oss 0.368 at `high`. gpt-oss's English runs are at `medium`,
   so one German gpt-oss seed was rerun at `medium` (2026-10-21): five-suite mean 0.471 against
   English 0.518 on the same seed (0.375 at `high`); the drop was mostly the level. Over seeds
   1-3 at `medium` (2026-10-22; seed 1 from an earlier commit, so added by hand): German 0.464,
   English 0.527, German lower on four suites and higher on the length ladder.
   R196 (2026-10-18) lets a compose run's seeds pool.
3. Headline at `high` (only gpt-oss lacks `high` runs; Sonnet and gemma4 are at `high`). At
   `high` gpt-oss hits the 32000-token budget on 23-66% of German answers. Probe, 2026-10-22
   (`runs/probe-high-budget.py`): 10 of those prompts re-asked with 64000 tokens (num_ctx 65536,
   the most that fits the 16 GB GPU): 7 finished at 19k-36k tokens, 1 ran past 64000, 2 hit the
   Ollama server stop (R166). Open: a protocol with a 64000 budget, accepting truncation, or
   `medium` as gpt-oss's level (departs from D15). Parked for now (2026-11-01): the release path comes first.
4. **Release path (spec D19, R197-R201), from 2026-11-01:** the checker audit is done. The
   reader stopped at 35 verdicts (R201), and 32 are scored
   (`docs/audits/2026-11-01-checker-audit/`): final agreement 28/29, three unsure. The one
   disagreement is closed by R202 (supervocalic asks for letters that need not be a real word).
   The frozen set v1 and `score` are built (R202-R204). Headline "4" stays as recorded, and new
   runs show mismatched fingerprints until the protocol 2 matrix gives headline "5". Release
   basics (2026-11-02, the user's choices): version 0.1.0, tagged `v0.1.0` locally, no PyPI;
   an outside-user README with the command reference moved to `docs/usage.md`; Apache-2.0 was
   already in place; a private GitHub repository first, public when the release is ready.
   Harness integration (Inspect AI) comes after the first release: `score` covers outside
   harnesses. The bench version is part of every suite fingerprint, so 0.1.0 results do not pool
   with 0.0.0 ones (R202 had moved every fingerprint already). The protocol 2 matrix is done and
   gives headline "5" (2026-11-28; English only, R194); German headline "1" (2026-12-01, D20,
   R205) is recorded. Gemini 3.1 Flash-Lite and Inkling 2 Mini
   are measured (2026-12-06); Qwen 3.8, Qwen4, Mistral 5 Flash and Nano (2026-12-21); Flint v1.1 (2026-12-29) and Muse
   Glimmer 1.5 (2026-12-31). Open (2026-12-31):
   - Models: Gemini 3.8 Flash, Mistral Large and
     Opus 5.6 (left out on cost); the matched-level Anthropic runs proposed on 2026-12-22 (on
     hold by the user); DeepSeek (API only); Kolibri (waits for Ollama support).
   - A harder tier, now pressing: Inkling, Flint and Gemini 3.1 Flash-Lite are near the
     ceiling.
   - A `matrix` command that runs the whole protocol for one model, resumable and with time
     windows, so outsiders can reproduce a headline without the batch scripts in `runs/`.
   - A generic OpenAI-compatible backend with a configurable URL, for vLLM, llama.cpp server,
     OpenRouter and DeepSeek.
   The repository is public since 2026-12-11. Hugging Face publishing waits for the release and the
   user's yes. The user approved the R202 German supervocalic text on 2026-11-25, so no German text
   awaits review.

## Workstreams, in recommended order

Workstreams 1, 3 and 4 are built as spec D13 (R150-R158, plan
`docs/plans/2026-10-07-power-refusals-headline.md`) and done through headline version "2"; the
protocol of workstream 2 and the per-provider exclusions of workstream 3 are built as D14
(`docs/plans/2026-10-09-protocol-exclusions.md`), with headline version "3". The split of
instance from sampling noise (R151) and paired model comparison are built as D16 (R178-R180).
Left of them: the Ollama server stops on gpt-oss's chronograms (R166), which a later Ollama
release may end.

### 1. Statistical power (cheap, mostly local)

- Several seeds (at least 3, ideally 5) for every suite that may enter a headline.
- Grow the small suites to about 50–100 instances: chronogram (10), vigilance (18), turns
  (5 conversations), length ladder (20).
- ~~Repeat sampling per instance to measure run-to-run variance; report it beside the Wilson
  intervals~~: built as `--samples K` and the sampling share (spec D16, R180), with paired model
  comparison by `report --compare` (R178-R179).
- Re-test the single-forbidden-letter finding with more seeds before any claim; check whether
  answer length or letter frequency explains it.
- Acceptance: each headline suite's 95% interval no wider than about ±0.1 on the reference
  models.

### 2. A complete, fair model matrix

- Fill the gaps at 0.4.0: Sonnet single easy/hard and compose 2/3; Opus beyond lipograms;
  gpt-oss hard, compose and transforms.
- Add models beyond Anthropic and small local ones: at least one OpenAI and one Google model, and
  strong open-weight models (for example Qwen and DeepSeek). Needs a backend per provider.
- ~~Fix one published protocol per model class~~: built as protocol "1" (spec D14, R159-R163);
  a new provider's rule is a new protocol version, added with its backend.
- Backends for OpenAI, Gemini and Mistral, the reasoning scale and per-call accounting with cost
  are built as spec D15 (R167-R177, R181) and smoke-tested on 2026-10-11 (D15, "Validation,
  smoke test"): `gpt-6.1-sol`, `gemini-3.8-flash` and `mistral-large-4-0` answer and are
  accounted. Gemini 3 has no `off` and Mistral Large 4 only `high` and `off`; Mistral at `high`
  needs the full 32000 tokens. Protocol 2 (R169) is in `data/protocol.toml`; matrix runs wait
  for the steps under "Next, from 2026-10-15" below.
- ~~Record and report tokens and cost per run.~~ Built (R175, R176).

### 3. Refusal-proof task design

- Transforms and positions are refused on the Anthropic API (spec D9 probes; D11 positions run,
  2026-10-07: 27 of 40). Either redesign (for example real words as acrostic targets instead of
  random letter strings, prose sources for transforms) and probe a small paid batch, or define a
  per-provider exclusion that the headline handles explicitly.
- Keep refusal rates reported separately, as extraction failures already are.

### 4. A defined headline score

- Choose the headline suites by evidence (separation across models, not at floor or ceiling):
  today lipograms, length ladder and vigilance.
- Define the aggregate and weighting, and how it handles excluded suites (workstream 3).
- Plan for saturation: a versioned harder tier, or retiring suites as models pass them.
- Check that suites measure different abilities: correlate per-suite scores across models.

### 5. Evidence the checkers are right

- External golden cases are 12.5% of denckring's (spec, "Risks"); raising that is upstream work
  and the single biggest credibility lever.
- Human audit of checker verdicts on a sample of real model answers (for example 100 answers
  across suites), reporting agreement.
- Human baseline on a small sample of instances per headline suite.

### 6. Frozen instances and a held-out set

- Publish a frozen, versioned instance set per suite (for example a Hugging Face dataset with a
  dataset card), so outside results compare without re-minting.
- If there is a leaderboard: a private held-out split of freshly minted instances, scored by the
  maintainer.

### 7. Release basics

- Done (2026-11-02): licence (Apache-2.0), version 0.1.0, README for outside users
  (`docs/usage.md` holds the full reference). Git remote: the private GitHub repository
  `senzelden/denckring-bench` (main and `v0.1.0` pushed 2026-11-02); public when the user says.
- Publish raw answers and manifests for every reported number (today in git-ignored `runs/`).
  Decided 2026-12-08 (spec D21): decision 1 is reversed for the protocol 2 results, which go
  out first as the Hugging Face dataset `dsenzel/denckring-bench-results` (CC-BY-4.0), with the
  GitHub repository made public at the same time. `denckring-bench export --out DIR RUN...`
  writes it (answers, runs, headlines, `raw/`, the card, three charts). Built on branch
  `results-dataset`; the upload and making either repository public each wait for the user's
  yes. 2026-12-09 (R212-R213): charts (`denckring-bench charts`, `docs/img/`), README rewrite
  around them, CI and Dependabot, `CITATION.cff`, the author named only as `senzelden`, no
  local paths in tracked files (branch `public-repo`).
  2026-12-10/11: `.envrc` and `CLAUDE.md` untracked (`.envrc.example`, `CONTRIBUTING.md`),
  history rewritten once to drop a personal `pass` entry path (`docs/history-rewrite.md` maps
  old commits to new), the GitHub repository recreated with the clean history, CI green on
  Linux, macOS and Windows, the dataset uploaded (export at `173ad40`). **Both public since
  2026-12-11.** The Anthropic SDK is on 2.x since 2026-12-22: `models.py` maps the
  `APIConnectionError` that wraps a stream cut mid-body to a model-call error, as before (R55).
  The `.envrc` `huggingface/token` entry is read-only: a future upload needs a write token there.
- Integration with a common harness (Inspect AI or lm-eval-harness): after the first release.
- Short technical report: `docs/report.md` (2026-12-22), with the outcome breakdown (R216,
  `denckring-bench analyse`) and the Artificial Analysis index beside the headlines. A preprint
  is open.
- Optionally German and French, which denckring supports.

## Operations notes for whoever continues

- **Local runs:** `uv run denckring-bench run --backend ollama --model <m> [--reasoning <level>] --seed 1
  --suite <s> --n <n> --out runs/local-<model>-<suite>-seed1-n<n>-v040.json`. Check `ollama ps`
  is idle first. Run each under a memory cap so a runaway cannot take the desktop down:
  `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 <command>`. (The 2026-10-07
  VS Code crashes were a different project's pytest, not the bench; a gpt-oss vigilance run peaks
  under 100 MB.)
- **Paid runs:** every paid run needs the user's explicit yes. Batch scripts read the key once
  (`eval "$(direnv export bash)"`) and refuse to start if it is empty, because gpg-agent's idle
  expiry locks a key read per run midway through a batch. Seed 1 and `--max-tokens 32000` so far.
- **Backups:** `runs/` holds every raw result and is git-ignored, so it is not on the GitHub
  remote. The published export on Hugging Face covers only the pooled protocol runs. The machine
  has one disk, so a backup has to leave it: `tar -cf - runs | zstd -19 -T0` makes an archive of
  about 13 MB (2026-12-25), and a SHA-256 of it is written beside it.
