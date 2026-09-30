# Plan: local models through Ollama (2026-09-30)

Why: Sonnet 5.5 sits near the ceiling at every level (pass@1 0.81 at easy and hard), so the
benchmark's spread is unknown. A weaker model shows whether the tasks separate models at all.
User decisions, 2026-09-30: run `gemma4:e4b-it-q4_K_M` (thinking on) and `apertus-8b:latest`
through the local Ollama server; each model's default sampling, with the bench's per-instance
seed passed to Ollama; run now, checking Ollama is idle before each run.

## Global constraints
Gate: `uv run pytest -q`, `uv run mypy --strict src tests`, `uv run ruff check .`,
`uv run ruff format --check .`. Tests never touch the network (Anthropic or Ollama): the
conftest guard covers both backends. One trailer `Assisted-by: Claude:<model-id>`; stage by
name; never push; nothing under `.superpowers/` is committed. Bash sandbox fails here: use
`dangerouslyDisableSandbox: true`.

## Task O — `OllamaModel`
- A second `Model` implementation for Ollama's native chat API (`POST /api/chat`,
  non-streaming is fine locally), selected on the CLI (`--backend anthropic|ollama`, default
  anthropic; `--ollama-url` default `http://localhost:11434`). Multi-turn (repair) works by
  sending the conversation's messages; the assistant's earlier `content` is replayed as sent.
- Sampling (R57): no temperature/top_p/top_k set by the bench — the model's own defaults — but
  `options.seed` = the instance's seed (a deterministic stand-in derived from the instance for
  fixture instances), `options.num_predict` = `--max-tokens`, and `options.num_ctx` set large
  enough for prompt + thinking + answer (Ollama's small default context would silently
  truncate; choose and document a value, e.g. 32768, bounded by the model's context length).
- Thinking (R58): `--think` (off by default) sends `think: true`; allowed only when the model
  reports the `thinking` capability (`/api/show`), otherwise a usage error. Thinking text is
  not graded and not replayed.
- Mapping: `done_reason` "stop" → `end_turn`, "length" → `max_tokens` (so `truncated` counts
  it); tokens from `prompt_eval_count` / `eval_count` (thinking included where Ollama counts
  it — document); latency the whole call. An HTTP error, transport error or malformed body is
  a `ModelCallError` (recorded per instance, R54); anything else propagates.
- Manifest records the backend, the Ollama server version, the model's digest, family,
  parameter size and quantisation (from `/api/tags` or `/api/show`), `think`, `num_ctx` and the
  seeding rule, so a local run is reproducible. The CLI's pre-run banner says local calls
  instead of "real API calls" and no `--allow-unreleased-upstream` or cost wording applies.
- Tests with a mock transport only: request shape (options, think, messages across a repair
  chain), response mapping, error mapping, capability check, manifest fields. Red-proof the
  capability check and the length mapping.
- Spec: D7 (manifest fields), a short note where models are discussed; README usage.

## Task L2 — local runs (controller)
Per model: seed 1, `n=3`, no repair, `--max-tokens 16000`, at `--level easy` and `--level
hard`, sequentially, only while `ollama ps` shows no other model loaded. gemma4 with `--think`.
