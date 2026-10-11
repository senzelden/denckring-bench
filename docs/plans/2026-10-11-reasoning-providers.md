# Reasoning levels, OpenAI/Gemini/Mistral backends, accounting and cost Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the bench on OpenAI, Gemini and Mistral as well as Anthropic and Ollama, at a
reasoning level chosen per run on one shared scale, with per-call accounting and cost in the
report.

**Architecture:** A `reasoning` module owns the scale and its per-backend mapping; `protocol.toml`
keeps every protocol version and protocol 2 takes the level as a recorded parameter. One
`api.ApiClient` (httpx2, server-sent events, retries) carries the three new backends, one module
each (`openai_backend.py`, `gemini.py`, `mistral.py`), all implementing the existing `Model`
protocol. `Completion` gains optional accounting fields; pooling and the headline key on
`model@level`; `report` adds latency percentiles and cost from a versioned `prices.toml`.

**Tech Stack:** Python 3.11+, uv, Typer, Pydantic v2, httpx2 (the bench's HTTP client), pytest,
mypy strict, ruff.

**Spec:** `docs/specs/2026-09-07-constraints-benchmark-design.md`, D15 (rulings R167-R177).
Provider facts: the research notes copied to `docs/plans/2026-10-11-provider-apis.md` (Task 1
copies them), each with its documentation URL.

## Global Constraints

- Gate, all four must pass: `uv run pytest -q`, `uv run mypy --strict src tests`,
  `uv run ruff check .`, `uv run ruff format --check .` (the last also formats Python blocks in
  `docs/*.md`).
- Tests never reach the network or spend money: every request goes through
  `AnthropicModel._send`, `OllamaClient._send` or the new `ApiClient._send`, each guarded in
  `tests/conftest.py`.
- No new runtime dependency: the three new backends use `httpx2`, as Ollama does.
- Levels, exactly: `off`, `low`, `medium`, `high`; default `high`. A level a model does not take
  is refused, never replaced by another.
- `max_tokens` 32000 stays the run default (protocol 2 keeps it).
- Results written before this plan must load, pool and rewrite byte for byte
  (`tests/test_composite.py` pins this): every new field defaults to `None` and is omitted from
  the JSON when `None`, unless a task says otherwise.
- Headline sets "0" to "3" stay as recorded; version "3" is judged under protocol "1".
- Keys only from the environment (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`); never
  write a key into a file.
- Commits: stage files by name; end each message with the single trailer
  `Assisted-by: Claude:<your model id>`. Never `Co-Authored-By:` or `Claude-Session:`.
- Comment and docstring style: match the surrounding code (rulings cited as `(R167)` etc.).

## Review Focus

- A 429 whose body names a used-up quota or credit (OpenAI `insufficient_quota`,
  `credit_balance_exhausted`, any code ending `_spend_limit_exceeded` or `_usage_limit_exceeded`;
  Gemini `RESOURCE_EXHAUSTED` with a quota message is retried, it is a rate limit) must not be
  retried six times with backoff: it is a recorded model error at once — pinned in Task 4.
- A stream that ends cleanly but without the provider's end marker (OpenAI no terminal event,
  Gemini no `finishReason`, Mistral no `[DONE]`) must be a `ModelCallError` carrying
  `SERVER_STOP`, never a short answer graded as complete — pinned in Tasks 5, 6, 7.
- A conversation whose earlier answer was a refusal or empty, on a new backend, must be continued
  with the placeholder text, not crash on a missing replay — pinned in Tasks 5, 6, 7.
- An old result (no `reasoning`, no accounting fields) must still pool with the same-model runs
  made before this plan, and must not pool with a new run at another level — pinned in Task 8.
- `--backend openai` without `OPENAI_API_KEY` set must refuse before any call with a message
  naming the variable and the `pass` entry — pinned in Task 4.

---

### Task 1: The reasoning scale and protocol versions (R167, R168, R169)

**Files:**
- Create: `src/denckring_bench/reasoning.py`
- Modify: `src/denckring_bench/data/protocol.toml`, `src/denckring_bench/protocol.py`
- Modify: `src/denckring_bench/models.py` (`SamplingParams.reasoning`, `Backend.name`,
  `Backend.reasoning_sent`)
- Modify: spec D15 (one sentence, below)
- Create: `docs/plans/2026-10-11-provider-apis.md` (copy of the controller's research notes,
  path given in the dispatch)
- Test: `tests/test_reasoning.py`, `tests/test_protocol.py`

**Interfaces:**
- Produces:
  - `reasoning.Level = Literal["off", "low", "medium", "high"]`, `reasoning.LEVELS: tuple[Level, ...]`
    in that order, `reasoning.DEFAULT: Level = "high"`.
  - `reasoning.OLLAMA_LEVELS: dict[str, tuple[str, ...]]` = `{"gptoss": ("low", "medium", "high")}`
    and `reasoning.OLLAMA_DEFAULT_LEVEL: dict[str, str]` = `{"gptoss": "medium"}` (family keyed).
  - `reasoning.level_of(manifest: Manifest) -> Level | None` (R168).
  - `SamplingParams.reasoning: Level | None = None` (omitted from JSON when `None`).
  - `Backend.name: Literal["anthropic", "ollama", "openai", "gemini", "mistral", "fake"]`;
    `Backend.reasoning_sent: str | None = None` (omitted when `None`).
  - `protocol.load(version: str | None = None) -> Protocol` (newest when `None`),
    `protocol.versions() -> tuple[str, ...]`, `protocol.PROTOCOL_VERSION = "2"` (newest),
    `protocol.departures(manifest, chosen: Protocol | None = None) -> tuple[str, ...]`.
  - `Protocol` fields: `version: str`, `max_tokens: int`, `anthropic_effort: str | None = None`
    (protocol 1 only), `ollama_think: bool | None = None` (protocol 1 only),
    `reasoning: Literal["recorded"] | None = None` (protocol 2: the level is a recorded parameter).

- [ ] **Step 1: Copy the research notes** given in the dispatch to
  `docs/plans/2026-10-11-provider-apis.md` unchanged, and amend spec D15 R167's Ollama sentence
  to: "On Ollama, `connect` refuses it before any call: levels come from `/api/show` where the
  server reports them, and otherwise from `reasoning.OLLAMA_LEVELS` by model family (Ollama
  0.24.0 reports none; `gptoss` takes low, medium and high, default medium); a thinking model of
  another family has `high` (think on) and `off` only."

- [ ] **Step 2: Write the failing tests** in `tests/test_reasoning.py`:

```python
"""The reasoning scale (spec D15, R167, R168). No network."""

import pytest

from denckring_bench.manifest import Manifest
from denckring_bench.models import Backend, OllamaInfo, SamplingParams
from denckring_bench.reasoning import LEVELS, level_of
from test_manifest import _fake_run


def _with(sampling: SamplingParams, backend: Backend | None) -> Manifest:
    m = _fake_run().manifest
    return m.model_copy(update={"sampling": sampling, "backend": backend})


def _ollama(family: str, think: bool | str | None) -> Backend:
    info = OllamaInfo(
        url="u", server_version="0.24.0", model="m", digest="d", family=family,
        parameter_size="1B", quantization_level="q", context_length=65536,
        capabilities=["completion", "thinking"], think=think, num_ctx=40960,
    )  # fmt: skip
    return Backend(name="ollama", seeded=True, ollama=info)


def test_the_scale_is_four_levels_in_order() -> None:
    assert LEVELS == ("off", "low", "medium", "high")


def test_a_recorded_level_is_the_level() -> None:
    m = _with(SamplingParams(max_tokens=32000, reasoning="low"), Backend(name="openai"))
    assert level_of(m) == "low"


@pytest.mark.parametrize(
    ("effort", "level"), [("high", "high"), ("medium", "medium"), ("low", "low"), (None, None)]
)
def test_an_old_anthropic_run_is_at_its_effort(effort: str | None, level: str | None) -> None:
    m = _with(SamplingParams(max_tokens=32000, effort=effort), Backend(name="anthropic"))
    assert level_of(m) == level


def test_an_old_anthropic_run_at_xhigh_has_no_level() -> None:
    m = _with(SamplingParams(max_tokens=32000, effort="xhigh"), Backend(name="anthropic"))
    assert level_of(m) is None


@pytest.mark.parametrize(
    ("family", "think", "level"),
    [("gemma4", True, "high"), ("gemma4", False, "off"), ("gptoss", True, "medium"),
     ("gptoss", False, "off"), ("gptoss", "high", "high"), ("llama", None, None)],
)  # fmt: skip
def test_an_old_ollama_run_is_at_what_its_think_meant(
    family: str, think: bool | str | None, level: str | None
) -> None:
    assert level_of(_with(SamplingParams(max_tokens=32000), _ollama(family, think))) == level


def test_a_fake_run_has_no_level() -> None:
    assert level_of(_with(SamplingParams(max_tokens=32000), Backend(name="fake"))) is None
```

  Note: `OllamaInfo.think` widens to `bool | str | None` in Task 2; until then the `"high"` case
  fails validation, so widen the annotation in this task (models.py) with the docstring
  "`think` as sent: a level name for a model with levels (R167)".

  In `tests/test_protocol.py`, add (keep every existing test, pointing them at `load("1")` where
  they test protocol 1's values):

```python
def test_every_version_is_kept_and_the_newest_is_the_default() -> None:
    assert protocol.versions() == ("1", "2")
    assert protocol.load().version == protocol.PROTOCOL_VERSION == "2"
    assert protocol.load("1").anthropic_effort == "high"


def test_protocol_2_judges_a_run_at_the_level_it_recorded() -> None:
    p2 = protocol.load("2")
    ok = _manifest(SamplingParams(max_tokens=32000, reasoning="low"), Backend(name="openai"))
    assert protocol.departures(ok, p2) == ()


def test_protocol_2_refuses_a_run_without_a_level() -> None:
    p2 = protocol.load("2")
    old = _manifest(SamplingParams(max_tokens=32000), Backend(name="anthropic"))
    assert protocol.departures(old, p2) == ("no reasoning level",)


def test_protocol_2_reads_an_old_runs_level() -> None:
    p2 = protocol.load("2")
    sonnet = _manifest(SamplingParams(max_tokens=32000, effort="high"), Backend(name="anthropic"))
    assert protocol.departures(sonnet, p2) == ()


def test_protocol_2_keeps_the_budget_and_the_context_floor() -> None:
    p2 = protocol.load("2")
    short = _manifest(SamplingParams(max_tokens=16000, reasoning="high"), Backend(name="openai"))
    assert protocol.departures(short, p2) == ("max_tokens 16000, not 32000",)
```

  (`_manifest(sampling, backend)` is the helper already in `tests/test_protocol.py`; if its
  signature differs, adapt the calls, not the assertions.) Also a test that an unknown version
  (`load("9")`) raises `MalformedTemplateFile` naming the known versions.

- [ ] **Step 3: Run them**: `uv run pytest tests/test_reasoning.py tests/test_protocol.py -q`;
  expected: import errors / failures.

- [ ] **Step 4: Implement.** `src/denckring_bench/reasoning.py`:

```python
"""One reasoning scale across backends (spec D15, R167, R168).

A run asks for a level; each backend maps it to exactly one provider setting and records what it
sent (`Backend.reasoning_sent`). A level a model does not take is refused, never replaced.
`level_of` reads a run's level, or derives it for a run made before the scale from what it
recorded.
"""

from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from denckring_bench.manifest import Manifest

Level = Literal["off", "low", "medium", "high"]
LEVELS: tuple[Level, ...] = get_args(Level)
DEFAULT: Level = "high"

#: Ollama model families whose `think` takes level names, where the server does not report them
#: (Ollama 0.24.0 reports none, R167), and each family's level for `think: true`.
OLLAMA_LEVELS: dict[str, tuple[str, ...]] = {"gptoss": ("low", "medium", "high")}
OLLAMA_DEFAULT_LEVEL: dict[str, str] = {"gptoss": "medium"}


def level_of(manifest: "Manifest") -> Level | None:
    """The run's reasoning level: recorded, or derived from an older run's settings (R168);
    `None` for a run with none (a fake, an Anthropic run at the API default or above high)."""
    if manifest.sampling.reasoning is not None:
        return manifest.sampling.reasoning
    backend = manifest.backend
    if backend is None:
        return None
    if backend.name == "anthropic":
        effort = manifest.sampling.effort
        return effort if effort in LEVELS else None  # type: ignore[return-value]
    if backend.name == "ollama" and backend.ollama is not None:
        think, family = backend.ollama.think, backend.ollama.family
        if think is False:
            return "off"
        if think is True:
            return "medium" if OLLAMA_DEFAULT_LEVEL.get(family) == "medium" else "high"
        if isinstance(think, str) and think in LEVELS:
            return think  # type: ignore[return-value]
    return None
```

  (Replace the `type: ignore`s with a narrowing helper if mypy strict allows one cleanly; no
  unused ignores.) `protocol.toml` becomes:

```toml
# The run protocols (spec D14, R159; D15, R169): what a model is run at, so results compare.
# Every version is kept; a new rule is a new version, and a version's values are never edited.

[versions."1"]
# Thinking and answer together, on every backend.
max_tokens = 32000
# Anthropic's effort.
anthropic_effort = "high"
# Ollama: think on for a model that reports the thinking capability.
ollama_think = true

[versions."2"]
max_tokens = 32000
# The reasoning level is a run parameter (`--reasoning`), recorded in the manifest (R167); a run
# complies at the level it recorded, and results are kept apart per level (R177).
reasoning = "recorded"
```

  `protocol.py`: `load(version=None)` reads `versions`, sets `version` from the table key, and
  validates; `versions()` returns the keys in file order; `PROTOCOL_VERSION = versions()[-1]`
  computed at import (keep it a module constant). `departures(manifest, chosen=None)` (default
  `load()`): the budget check as now; if `chosen.reasoning == "recorded"`, append
  `"no reasoning level"` when `level_of(manifest) is None` (fake runs: a manifest whose backend
  is `None` or `fake` skips the level check, as protocol 1 judged a fake on sampling alone);
  protocol 1's Anthropic/Ollama checks run only when the version sets them (`anthropic_effort`,
  `ollama_think` not `None`); the Ollama `num_ctx` floor applies under every version. Update
  every caller that relied on `load()` meaning protocol 1: `headline.py` must judge a set by
  `load(chosen.protocol)` (the set's own version), and pooling's `departures` must be computed
  against... see Task 8 — for now keep `pooling` calling `departures(manifest)` (newest), and
  make `headline` recompute departures for its set's version. Run the whole suite; fix tests
  whose expectations named protocol 1 as the default (they now name `load("1")` explicitly).

- [ ] **Step 5: Run the gate.** All four commands pass.

- [ ] **Step 6: Commit** (`reasoning.py`, `protocol.py`, `protocol.toml`, `models.py`,
  `headline.py` if touched, the tests, the spec, the notes):
  `feat(reasoning): one level scale and protocol 2 beside protocol 1 (R167-R169)`.

---

### Task 2: `--reasoning` on Anthropic and Ollama (R167)

**Files:**
- Modify: `src/denckring_bench/cli.py` (`run` options), `src/denckring_bench/models.py`
  (`AnthropicModel`, `OllamaModel.connect`, `OllamaModel.converse`, `_Show`)
- Test: `tests/test_cli.py`, `tests/test_ollama.py`, `tests/test_models.py`

**Interfaces:**
- Consumes: `reasoning.Level`, `LEVELS`, `DEFAULT`, `OLLAMA_LEVELS`, `OLLAMA_DEFAULT_LEVEL`.
- Produces:
  - CLI: `--reasoning [off|low|medium|high]` (default `high`); `--effort`, `--think/--no-think`
    removed (a clear Typer "no such option" is enough).
  - `AnthropicModel(model_id, client=None, *, reasoning: Level = "high")`; `backend` becomes an
    instance attribute `Backend(name="anthropic", reasoning_sent=...)`: `effort=low|medium|high`
    or `thinking=disabled`. `SamplingParams` built by the CLI carries `reasoning=level` and, on
    Anthropic, `effort=level` for low/medium/high (`None` for off) so protocol 1's check still
    reads it.
  - `OllamaModel.connect(model_id, *, client, reasoning: Level = "high", num_ctx=..., num_gpu=None)`
    replaces `think=`; raises `OllamaSetupError(option="--reasoning")` for a level the model
    lacks. `OllamaInfo.think` is what is sent: `False` (off), `True` (high on a model without
    levels), a level string (a model with levels), `None` (a model without thinking, which takes
    only `off`... see below). `OllamaInfo.think_levels: list[str] | None = None` (omitted when
    `None`) records the levels used to decide.

- [ ] **Step 1: Failing tests.**
  - Anthropic request shape (stub client, as the existing `tests/test_models.py` tests do):
    `reasoning="low"` sends `output_config={"effort": "low"}` and no `thinking`; `"off"` sends
    `thinking={"type": "disabled"}` and no `output_config`; `"high"` sends effort high. The
    model's `backend.reasoning_sent` is `"effort=low"` / `"thinking=disabled"`.
  - Ollama `connect` (MockTransport server as in `tests/test_ollama.py`): a `gptoss`-family
    thinking model at `medium` sends `think: "medium"`; at `high` sends `"high"`; at `off` sends
    `false`; a `gemma4`-family thinking model at `high` sends `true`, at `off` `false`, at `low`
    raises `OllamaSetupError` whose message names the levels it takes (`off, high`) and whose
    `option` is `--reasoning`; a model without the thinking capability takes `off` (sends no
    `think`, `info.think is None`) and refuses `low|medium|high` with "has no thinking";
    `/api/show` returning `"thinking": {"values": ["low", "high"]}` (a newer server) makes those
    the levels regardless of family.
  - CLI: `run --fake --reasoning low` records `sampling.reasoning == "low"`; `--reasoning max`
    is a BadParameter listing the four levels; `--effort high` is "No such option".
- [ ] **Step 2: Run them**; expected FAIL.
- [ ] **Step 3: Implement.** `_Show` gains `thinking: _Thinking | None = None` with
  `values: list[str | bool] = []` (strict model; keep string values only). Ollama's
  `converse` sends `body["think"] = self.info.think` when not `None` (it already does; the type
  widens). Remove the `params.effort is not None` refusal only if it blocks the new sampling (the
  CLI no longer sets effort on Ollama, so keep it). CLI: replace the two options with
  `reasoning: Annotated[str, typer.Option(help="Reasoning level: off, low, medium or high (spec D15, R167); default high.")] = "high"`,
  validated by a `_reasoning(value) -> Level` like `_backend`. Update the planned-line text to
  name the level and what is sent. Update every test and README line that used `--think`,
  `--no-think` or `--effort`.
- [ ] **Step 4: Gate.**
- [ ] **Step 5: Commit**: `feat(cli): --reasoning replaces --effort and --think (R167)`.

---

### Task 3: Per-call accounting on Anthropic and Ollama (R175)

**Files:**
- Modify: `src/denckring_bench/models.py` (`Completion`, `AnthropicModel`, `OllamaModel`),
  `src/denckring_bench/manifest.py` (`Manifest.finished_at`), `src/denckring_bench/run.py`
  (set `finished_at` when the run ends)
- Test: `tests/test_accounting.py`; update `tests/test_composite.py` key pins only for keys that
  are always written (none should be: all new fields are omitted when `None`)

**Interfaces:**
- Produces on `Completion` (all `None` default, all omitted from the JSON when `None`):
  `thinking_tokens: int | None`, `cache_read_tokens: int | None`,
  `cache_write_tokens: int | None`, `first_token_s: float | None`, `request_id: str | None`,
  `retries: int | None`. `Manifest.finished_at: str | None = None` (ISO-8601 UTC, same format as
  `started_at`; omitted when `None`).

- [ ] **Step 1: Failing tests** (`tests/test_accounting.py`):
  - an Anthropic stub stream whose final message has `usage.output_tokens_details.thinking_tokens
    = 1200`, `cache_read_input_tokens = 50`, `cache_creation_input_tokens = 7` and `_request_id
    = "req_1"` gives a `Completion` with those values and `first_token_s` not `None` and `<=
    latency_s`; `retries is None` (the SDK does not report them).
  - an Ollama streamed reply gives `first_token_s` set, `thinking_tokens is None`,
    `request_id is None`.
  - `Completion(...)` with every new field `None` dumps to exactly the old key set (the
    test asserts `set(c.model_dump(mode="json", exclude_none=...))` the way the repo serialises;
    find how `RunResult.write` dumps and assert on its output).
  - a fake run's manifest has `finished_at` >= `started_at`; `test_an_old_result_reserialises_
    byte_for_byte_as_before_composites` still passes unchanged.
- [ ] **Step 2: Run**; FAIL.
- [ ] **Step 3: Implement.** Omit-when-`None`: follow the pattern the repo already uses for
  `InstanceRecord.placeholder_turns` ("omitted from the JSON when none") — find it and reuse it
  (a `model_serializer`/`field_serializer` or `exclude` mechanism; do not switch the whole dump to
  `exclude_none`, which would drop other `None`s old results keep). Anthropic: iterate the
  stream's events to time the first one (`first_token_s`) before `get_final_message()`; read
  `message.usage.output_tokens_details.thinking_tokens` (may be absent: `None`),
  `cache_read_input_tokens`, `cache_creation_input_tokens`, `message._request_id`. Ollama: time
  the first chunk inside `post_stream` (return it alongside the chunks, or time in `converse`
  by making `post_stream` yield lazily — keep the conftest guard's signature working).
- [ ] **Step 4: Gate.**
- [ ] **Step 5: Commit**: `feat(accounting): thinking and cache tokens, time to first token, request id, finished_at (R175)`.

---

### Task 4: One HTTP client for the APIs, setup errors and keys (R170, R171)

**Files:**
- Create: `src/denckring_bench/api.py`
- Modify: `src/denckring_bench/models.py` (`ModelSetupError`), `src/denckring_bench/cli.py`
  (catch `ModelSetupError`: exit 2, keep the journal), `tests/conftest.py` (guard
  `ApiClient._send`)
- Test: `tests/test_api.py`

**Interfaces:**
- Produces:
  - `models.ModelSetupError(Exception)` — not a `ModelCallError` subclass, so the run loop's
    per-instance catch never records it.
  - `api.ServerEvent` (frozen dataclass): `event: str | None`, `data: str`.
  - `api.ApiClient(base_url: str, headers: Mapping[str, str], *, transport:
    httpx2.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep)`;
    `.stream(path: str, body: dict[str, Any]) -> Streamed` where `Streamed` (frozen dataclass)
    has `events: list[ServerEvent]`, `first_event_s: float | None`, `retries: int`,
    `request_id: str | None` (from the response headers `x-request-id`, `request-id`, or
    `x-goog-request-id`... take the first present). `_send(self, method, path, body, *,
    stream: bool) -> httpx2.Response` is the one network exit (guarded).
  - `api.RETRY_STATUS = frozenset({429, 500, 502, 503, 504, 529})`,
    `api.SETUP_STATUS = frozenset({400, 401, 403, 404})`, `api.MAX_RETRIES = 6`.
  - `api.require_key(variable: str, entry: str) -> str`: the environment value, or raise
    `ModelSetupError(f"{variable} is not set; put the key in pass ({entry}) and allow .envrc")`.
  - `api.TIMEOUT = httpx2.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)`.

- [ ] **Step 1: Failing tests** (`tests/test_api.py`, all on `httpx2.MockTransport`, `sleep`
  recorded instead of slept):
  - SSE parsing: `event: a\ndata: {"x":1}\n\n`, multi-line `data:` joined with `\n`,
    comment lines (`: keep-alive`) ignored, CRLF line ends, a final event without a trailing
    blank line still delivered, `data: [DONE]` delivered as data `[DONE]` (the backend decides).
  - 503 then 200: one retry, `retries == 1`, slept the backoff; `Retry-After: 3` honoured
    (slept 3.0); `Retry-After` as an HTTP date is parsed.
  - 429 with JSON body `{"error": {"code": "insufficient_quota"}}` (and each of
    `credit_balance_exhausted`, `x_spend_limit_exceeded`, `y_usage_limit_exceeded`): no retry,
    raises `ModelCallError` whose message includes the code.
  - seven 503s: raises `ModelCallError` after `MAX_RETRIES` retries naming the status.
  - 400/401/403/404: raises `ModelSetupError` with the provider's error message, no retry.
  - a connection error mid-stream (`httpx2.ReadError` raised by the transport's stream):
    `ModelCallError`.
  - `require_key` with the variable unset raises `ModelSetupError` naming variable and entry.
  - CLI: a model double whose `converse` raises `ModelSetupError("bad model")` on the first call
    makes `run` exit 2 with `error: ... bad model` on stderr, writes no result, and leaves the
    journal in place (the existing journal checks show the paths).
- [ ] **Step 2: Run**; FAIL.
- [ ] **Step 3: Implement.** Backoff: `min(60, 2 ** attempt) * (0.5 + random() / 2)` unless
  `Retry-After` gives a delay. Parse the stream with `response.iter_lines()` inside the httpx2
  streaming context (as `OllamaClient.post_stream` does); record the time of the first line.
  Error bodies: read JSON if possible; the message is `error.message` (OpenAI/Mistral),
  `error.message` (Gemini also nests under `error`), else the text, truncated to 500 chars.
  conftest: add `guarded_api` refusing unless `self._transport` is an `httpx2.MockTransport`,
  following `guarded_ollama`. CLI: wrap the `run(...)` call: `except ModelSetupError as error:`
  echo `error: {client.id}: {error}; the journal {journal} keeps any records made` to stderr and
  `raise typer.Exit(2)`.
- [ ] **Step 4: Gate.**
- [ ] **Step 5: Commit**: `feat(api): streaming HTTP client with retries; setup errors stop a run (R170, R171)`.

---

### Task 5: The OpenAI backend (R172)

**Files:**
- Create: `src/denckring_bench/openai_backend.py`
- Modify: `src/denckring_bench/models.py` (`replay_turn`, `placeholder_turn` dispatch),
  `src/denckring_bench/run.py` (the two `backend.name == "anthropic"` branches become "an API
  backend": `{"anthropic", "openai", "gemini", "mistral"}` as `models.API_BACKENDS`),
  `src/denckring_bench/cli.py` (`BACKENDS`, model construction, `--model` required)
- Test: `tests/test_openai.py`

**Interfaces:**
- Consumes: `api.ApiClient`, `api.require_key`, `ModelSetupError`, `ModelCallError`,
  `SERVER_STOP`, `Completion` (with accounting fields), `Turn`, `reasoning.Level`.
- Produces: `OpenAIModel(model_id: str, *, client: ApiClient, reasoning: Level)`;
  `OpenAIModel.from_env(model_id, reasoning) -> OpenAIModel` (key `OPENAI_API_KEY`, entry
  `api/openai`, base `https://api.openai.com`); `backend = Backend(name="openai", seeded=False,
  reasoning_sent=f"effort={EFFORT[reasoning]}")` with `EFFORT = {"off": "none", "low": "low",
  "medium": "medium", "high": "high"}`; `models.API_BACKENDS: frozenset[str]`.
  Replay value: `_OpenAIReplay(items: list[dict[str, Any]])`.

- [ ] **Step 1: Failing tests** (MockTransport serving SSE built by a helper
  `_sse(*events: tuple[str, dict])`):
  - request: `POST /v1/responses`, header `Authorization: Bearer k`, body has `model`,
    `stream: true`, `store: false`, `max_output_tokens: 32000`, `reasoning: {"effort": "low"}`,
    `input: [{"role": "user", "content": "p"}]`, no `seed`.
  - a stream `response.created`, `response.output_text.delta` ×2, `response.completed` (with
    `response.output` = a reasoning item with `encrypted_content` + a message item with
    `output_text`, `response.usage` = `{input_tokens: 10, output_tokens: 90,
    output_tokens_details: {reasoning_tokens: 60}, input_tokens_details: {cached_tokens: 4}}`,
    `response.model` = `"gpt-x-2026-09-01"`, `response.id` = `"resp_1"`) gives text = the
    message's `output_text`, stop `end_turn`, tokens 10/90, thinking 60, cache read 4, model the
    snapshot, `request_id` `"resp_1"`.
  - `response.incomplete` with `incomplete_details.reason` `max_output_tokens`: stop
    `max_tokens`, text whatever arrived (possibly `""`); with `content_filter`: stop `refusal`,
    category `content_filter`.
  - a message item with a `refusal` content part: stop `refusal`, category `refusal`, text `""`.
  - `response.failed` / an `error` event: `ModelCallError` with its message.
  - a stream ending after deltas with no terminal event: `ModelCallError` whose text contains
    `SERVER_STOP`.
  - a second turn sends `input` = first user message, then the first answer's output items
    unchanged (the reasoning item with its `encrypted_content`), then the new user message.
  - `placeholder_turn(backend, turn, "…")` replays `[{"role": "assistant", "content": "…"}]`;
    `replay_turn` from a saved completion replays its text the same way (thinking dropped).
  - CLI: `--backend openai` without `--model` is a BadParameter; without the key, exit 2 with
    the `require_key` message, before any call.
- [ ] **Step 2: Run**; FAIL.
- [ ] **Step 3: Implement** following the event table in R172. Text: prefer the terminal
  response's `output` message items (`output_text` parts concatenated) over the deltas (deltas
  only if the terminal response carries no output). `first_token_s` and `retries` and
  `request_id` from `Streamed` (prefer `response.id` for `request_id`). 400 for a level the
  model does not take arrives as `ModelSetupError` from the client (R170).
- [ ] **Step 4: Gate.**
- [ ] **Step 5: Commit**: `feat(openai): Responses API backend (R172)`.

---

### Task 6: The Gemini backend (R173)

**Files:**
- Create: `src/denckring_bench/gemini.py`
- Modify: `models.py` (`replay_turn`/`placeholder_turn` dispatch), `cli.py` (`BACKENDS`,
  construction)
- Test: `tests/test_gemini.py`

**Interfaces:**
- Produces: `GeminiModel(model_id, *, client: ApiClient, reasoning: Level)`,
  `GeminiModel.from_env(model_id, reasoning)` (key `GEMINI_API_KEY`, entry `api/google`, base
  `https://generativelanguage.googleapis.com`, header `x-goog-api-key`); `backend =
  Backend(name="gemini", seeded=True, reasoning_sent=...)`: `thinkingBudget=0` for off,
  `thinkingLevel=<level>` otherwise. Replay value `_GeminiReplay(parts: list[dict[str, Any]])`.
  `REFUSAL_REASONS = frozenset({"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE"})`.

- [ ] **Step 1: Failing tests:**
  - request: `POST /v1beta/models/gemini-x:streamGenerateContent?alt=sse`, header
    `x-goog-api-key: k`, body `contents: [{"role": "user", "parts": [{"text": "p"}]}]`,
    `generationConfig: {"maxOutputTokens": 32000, "seed": <call seed>, "thinkingConfig":
    {"thinkingLevel": "high"}}`; at off `{"thinkingBudget": 0}`.
  - chunks with parts `{"text": "a", "thought": true}` and `{"text": "b"}`,
    `{"text": "c", "thoughtSignature": "sig"}`, the last chunk with `finishReason: "STOP"` and
    `usageMetadata: {promptTokenCount: 5, candidatesTokenCount: 20, thoughtsTokenCount: 30,
    cachedContentTokenCount: 2}`, `modelVersion: "gemini-x-001"`, `responseId: "r1"`: text
    `"bc"`, stop `end_turn`, input 5, output 50, thinking 30, cache read 2, model
    `gemini-x-001`, request id `r1`.
  - `MAX_TOKENS` → `max_tokens`; each of `REFUSAL_REASONS` → `refusal` with the lower-cased
    reason as category; `promptFeedback.blockReason: "SAFETY"` with no candidates → `refusal`,
    category `safety`; `OTHER` finish reason → `ModelCallError`.
  - no chunk with a `finishReason` → `ModelCallError` containing `SERVER_STOP`.
  - a second turn sends the first answer as `{"role": "model", "parts": [...]}` with every part
    unchanged, `thought` parts and `thoughtSignature` included.
  - placeholder / saved replay: `{"role": "model", "parts": [{"text": "…"}]}`.
- [ ] **Step 2: Run**; FAIL. **Step 3: Implement.** **Step 4: Gate.**
- [ ] **Step 5: Commit**: `feat(gemini): Gemini API backend (R173)`.

---

### Task 7: The Mistral backend (R174)

**Files:**
- Create: `src/denckring_bench/mistral.py`
- Modify: `models.py` (dispatch), `cli.py` (`BACKENDS`, construction)
- Test: `tests/test_mistral.py`

**Interfaces:**
- Produces: `MistralModel(model_id, *, client: ApiClient, reasoning: Level)`,
  `MistralModel.from_env(model_id, reasoning)` (key `MISTRAL_API_KEY`, entry `api/mistral`, base
  `https://api.mistral.ai`); `backend = Backend(name="mistral", seeded=True,
  reasoning_sent=f"reasoning_effort={EFFORT[level]}")` with `off` → `none`. Replay value
  `_MistralReplay(content: str | list[dict[str, Any]])`.

- [ ] **Step 1: Failing tests:**
  - request: `POST /v1/chat/completions`, bearer key, body `model`, `stream: true`,
    `max_tokens: 32000`, `random_seed: <call seed>`, `reasoning_effort: "high"`, `messages`.
  - a stream whose deltas carry `content` first as a list `[{"type": "thinking", "thinking":
    [{"type": "text", "text": "t"}]}]`, then `[{"type": "text", "text": "a"}]`, then the string
    `"b"`, a chunk with `finish_reason: "stop"` and `usage: {prompt_tokens: 3,
    completion_tokens: 9}`, then `data: [DONE]`: text `"ab"`, stop `end_turn`, tokens 3/9,
    thinking `None`, request id the chunk `id`.
  - `length` and `model_length` → `max_tokens`; `error` → `ModelCallError`.
  - deltas then `[DONE]` with no `finish_reason` → `ModelCallError`; a `finish_reason` without
    `[DONE]` → `ModelCallError` containing `SERVER_STOP`.
  - a second turn sends the first answer as an assistant message whose `content` is the list of
    chunks (thinking chunk first, then the text), merged from the deltas; at `off` (string
    deltas only) the content is the string.
  - placeholder / saved replay: `{"role": "assistant", "content": "…"}`.
- [ ] **Step 2: Run**; FAIL. **Step 3: Implement** (merge adjacent text chunks; keep thinking
  chunks' inner text lists concatenated per chunk). **Step 4: Gate.**
- [ ] **Step 5: Commit**: `feat(mistral): Mistral chat backend (R174)`.

---

### Task 8: Results per level (R177)

**Files:**
- Modify: `src/denckring_bench/pooling.py`, `src/denckring_bench/headline.py`,
  `src/denckring_bench/cli.py` (`report`, `_pooled_line`, `_headline_line`)
- Test: `tests/test_pooling.py`, `tests/test_headline.py`

**Interfaces:**
- Consumes: `reasoning.level_of`, `protocol.load(version)`, `protocol.departures(manifest, chosen)`.
- Produces: `PooledSuite.level: Level | None`; `PooledSuite.subject` property:
  `f"{model_id}@{level}"` or `model_id` when `level is None`; `pool` groups by
  `(model_id, level, label)`; `headline.headline(subject, pooled, chosen)` keys on `subject`;
  `criterion` uses only pooled suites at `level == "high"` (R177) and says so in its header line
  (`criterion (spec D13, R157; at reasoning high, D15 R177):`); `PooledSuite.departures` is
  computed against the newest protocol, and `headline` recomputes them against `chosen.protocol`.

- [ ] **Step 1: Failing tests:**
  - two runs of one model and suite at `low` and `high` (new manifests, `reasoning` recorded)
    pool as two suites, subjects `m@low` and `m@high`; they would have raised
    `IncompatibleRuns` before (sampling differs).
  - an old Sonnet-shaped manifest (effort high, no `reasoning`) and a new one at
    `reasoning="high", effort="high"` of the same seed set do not pool together (sampling
    differs — they are different recordings) but both report subject `claude…@high`; pin the
    `IncompatibleRuns` message, which must name `sampling`.
  - `report` prints `model=gpt-oss:20b@medium` for the protocol 1 gpt-oss runs (old manifests,
    gptoss family, think true) and the headline v3 line under it, judged under protocol 1.
  - `criterion` ignores a suite pooled only at `medium` and prints the header above.
- [ ] **Step 2: Run**; FAIL. **Step 3: Implement.** **Step 4: Gate.**
- [ ] **Step 5: Commit**: `feat(report): results and headlines per reasoning level (R177)`.

---

### Task 9: Latency, thinking and cost in the report (R175, R176)

**Files:**
- Create: `src/denckring_bench/prices.py`, `src/denckring_bench/data/prices.toml`
- Modify: `src/denckring_bench/cli.py` (`report` lines), `src/denckring_bench/pooling.py` (if
  the numbers are computed there)
- Test: `tests/test_prices.py`, `tests/test_pooling.py`

**Interfaces:**
- Produces:
  - `prices.toml`: `version = "1"`; `[[price]]` entries with `backend`, `model`, `since`
    (date), `input`, `output`, `cache_read`, `cache_write` (USD per million tokens; omitted
    keys mean the provider does not charge that kind), `source` (pricing page URL).
  - `prices.Price` (pydantic), `prices.load() -> PriceTable`, `PriceTable.version`,
    `PriceTable.price(backend: str, model: str, on: date) -> Price | None` (the latest entry
    with `since <= on`; a model id matches an entry exactly or as a dated snapshot of it,
    `entry.model + "-"` prefix), `prices.cost(completions, price) -> float` (input −
    cache read − cache write at `input`, cache read at `cache_read`, cache write at
    `cache_write`, output (thinking included) at `output`).
  - Pooled line additions: `latency median=..s p95=..s first token median=..s` (only the
    medians/percentiles of present values; omitted when none), `thinking per answer=N` where
    known, `cost=$X.XX (prices v1)` or `cost n/a`; Ollama prints no cost. Per model, after the
    headline line: `runs: N, wall clock H:MM` (from `started_at`/`finished_at` where both exist)
    and the model's total cost.
- [ ] **Step 1: Prices.** Read each provider's official pricing page (WebFetch) for the models
  the bench has run or will run first: `claude-sonnet-5-5`, `claude-opus-5-5`, the current
  OpenAI, Gemini and Mistral flagships named in `docs/plans/2026-10-11-provider-apis.md`. Enter
  only prices you read on the page, with its URL and the date you read it as `since` unless the
  page states another. A price you cannot read is left out (the report then says `cost n/a`).
- [ ] **Step 2: Failing tests:** price lookup by date and snapshot prefix; the cost arithmetic
  on a hand-made completion list (cache tokens subtracted from input once); a missing model is
  `None`; the pooled line contains `cost n/a` for an unpriced model and a dollar amount for a
  priced one; `latency median=` appears when latencies exist; an Ollama suite prints no cost.
- [ ] **Step 3: Run**; FAIL. **Step 4: Implement.** **Step 5: Gate.**
- [ ] **Step 6: Commit**: `feat(report): latency percentiles, thinking tokens and cost (R175, R176)`.

---

### Task 10: Docs and keys

**Files:**
- Modify: `README.md` (backends, `--reasoning`, keys, accounting and cost lines),
  `CLAUDE.md` (a paragraph after the run-protocol paragraph: the reasoning scale, the three
  backends and their modules, `ApiClient` as the guarded network exit, `prices.toml` versioned),
  `docs/roadmap.md` (workstream 2: backends built; status date), `.envrc`
- Test: none beyond the gate.

- [ ] **Step 1:** Add to `.envrc`, after the Anthropic line:

```
use_pass_optional OPENAI_API_KEY api/openai
use_pass_optional GEMINI_API_KEY api/google
use_pass_optional MISTRAL_API_KEY api/mistral
```

- [ ] **Step 2:** Update the docs as listed. README: one example per backend
  (`denckring-bench run --backend openai --model <id> --reasoning low ...`), the four levels and
  what each backend sends (the R167 table), that `--model` is required for the three, the
  `pass insert api/openai` (etc.) step, and the new report fields.
- [ ] **Step 3:** Gate (ruff format checks Markdown code blocks).
- [ ] **Step 4: Commit**: `docs: reasoning levels, three backends, keys, accounting and cost (D15)`.

---

### Task 11: Smoke test (operations, controller; needs the user's yes)

Not for a subagent. After the final review and merge: ask the user for the smoke test (about 5
calls per provider on `--suite vigilance --n 1` or similar, at `high` and at `off`), with the
model ids, after they have run `pass insert` for the three entries. Record the *to verify* items
of D15 as "Validation, smoke test" in the spec, fix any mapping the live APIs contradict, and
update the roadmap.
