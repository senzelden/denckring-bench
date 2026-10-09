# Run protocol, Ollama streaming and per-provider exclusions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bind results to one run protocol (32000-token budget, thinking on), stream Ollama
replies so gpt-oss's long answers stop being lost, and exclude refused suites per provider.

**Architecture:** Two small data files (`protocol.toml`, `exclusions.toml`) with one module each
(`protocol.py`, `exclusions.py`). Compliance is computed from the manifest's existing fields, so
old runs are judged by what they recorded. Pooling carries each suite's departures and backend
name; the headline set gains a `protocol` from version "3"; `report` prints compliance and
exclusions. `OllamaModel` switches to `stream: true`.

**Tech Stack:** Python 3.11+, uv, Typer, Pydantic v2, httpx2 (the bench's HTTP client), pytest,
mypy strict, ruff.

**Spec:** `docs/specs/2026-09-07-constraints-benchmark-design.md`, D14 (rulings R159-R165).

## Global Constraints

- Gate, all four must pass: `uv run pytest -q`, `uv run mypy --strict src tests`,
  `uv run ruff check .`, `uv run ruff format --check .`.
- Tests never reach the network: `tests/conftest.py` guards `OllamaClient._send` and
  `AnthropicModel._send`; keep every new request path going through them.
- Protocol "1": `max_tokens` 32000 on every backend; Anthropic `effort` "high"; Ollama `think` on
  for a model whose `/api/show` capabilities include `thinking`; Ollama `num_ctx` at least
  `max_tokens + PROMPT_RESERVE` (1024).
- New defaults: `--max-tokens` 32000, `DEFAULT_NUM_CTX` 40960, `--think/--no-think` defaulting to
  on for a thinking-capable model.
- Ollama stream read timeout: 600 s between chunks.
- Headline sets "0", "1", "2" stay exactly as recorded (no `protocol`); "3" and later require one.
- Exclusions on `anthropic`: `positions`, `transforms-easy`, `transforms-hard`.
- Commits: stage files by name; end each message with the single trailer
  `Assisted-by: Claude:claude-opus-5-5`. Never `Co-Authored-By:`.
- Comment and docstring style: match the surrounding code (rulings cited as `(R159)` etc.).

## Review Focus

- A manifest written before D14 (no new fields): Sonnet's 32000/"high" run must comply, a local
  16000 run must list `max_tokens 16000, not 32000` — pinned in Task 2 with manifests built from
  the old field values.
- An Ollama stream that stops without a `done: true` chunk (server dropped the connection) must
  be a `ModelCallError`, never a silently truncated answer — pinned in Task 1.
- An Ollama stream line carrying `{"error": "..."}` mid-answer must become a `ModelCallError`
  with that message — pinned in Task 1.
- A model without the thinking capability under the new `--think` default must run, never be
  sent `think`, and still comply — pinned in Task 2.
- A suite run with `--allow-excluded` pools and prints like any other, with no "not run" line for
  it — pinned in Task 4.

---

### Task 1: Ollama streams its replies (R162)

**Files:**
- Modify: `src/denckring_bench/models.py` (`OLLAMA_TIMEOUT`, `OllamaClient`, `OllamaModel.converse`)
- Modify: `tests/conftest.py` (guard signature)
- Test: `tests/test_ollama.py`

**Interfaces:**
- Produces: `OllamaClient.post_stream(path: str, body: dict[str, Any]) -> list[dict[str, Any]]`
  (every NDJSON line, parsed, in order). `OllamaClient._send(method, path, body, *, stream=False)
  -> httpx2.Response`. `/api/chat` requests carry `"stream": True`.

- [ ] **Step 1: Make the fake server stream.** In `tests/test_ollama.py`, add a helper and make
  `Server.handle` answer a `stream: true` chat body with NDJSON built from the chat dict:

```python
def _ndjson(chat: dict[str, Any], pieces: int = 3) -> httpx.Response:
    """`chat` as the 0.24.0 server streams it: the content in `pieces` chunks with `done`
    false (thinking first, as its own chunk), then a final chunk with `done` and the counts and
    an empty content. A `done` false `chat` streams no final chunk."""
    message = chat.get("message", {})
    lines: list[dict[str, Any]] = []
    base = {"model": chat.get("model"), "created_at": chat.get("created_at")}
    if message.get("thinking"):
        lines.append(
            {
                **base,
                "message": {"role": "assistant", "content": "", "thinking": message["thinking"]},
                "done": False,
            }
        )
    content = message.get("content", "")
    step = max(1, -(-len(content) // pieces))
    for i in range(0, len(content), step):
        lines.append(
            {
                **base,
                "message": {"role": "assistant", "content": content[i : i + step]},
                "done": False,
            }
        )
    if chat.get("done", True):
        final = {k: v for k, v in chat.items() if k != "message"}
        final["message"] = {"role": "assistant", "content": ""}
        lines.append(final)
    body = "".join(json.dumps(line) + "\n" for line in lines)
    return httpx.Response(200, text=body, headers={"content-type": "application/x-ndjson"})
```

  In `Server.handle`, for `/api/chat`: when the handler is a list, return
  `_ndjson(self._chat[...])` if `body.get("stream")` else the plain JSON as now. Callable
  handlers keep returning what they return.

- [ ] **Step 2: Write the failing tests.**

```python
def test_a_chat_is_streamed_and_assembled() -> None:
    server = Server([_chat("```\nhello world\n```", eval_count=16)])
    turn = _model(server).complete("p", params=PARAMS, seed=1)
    assert server.chats[-1]["stream"] is True
    assert turn.completion.text == "```\nhello world\n```"
    assert turn.completion.stop_reason == "end_turn" and turn.completion.output_tokens == 16


def test_a_stream_without_its_final_chunk_is_a_model_call_error() -> None:
    server = Server([_chat(done=False)])
    with pytest.raises(ModelCallError, match="not finished"):
        _model(server).complete("p", params=PARAMS, seed=1)


def test_an_error_line_in_the_stream_is_a_model_call_error() -> None:
    def broken(body: dict[str, Any]) -> httpx.Response:
        text = (
            json.dumps(
                {"model": THINKER, "message": {"role": "assistant", "content": "a"}, "done": False}
            )
            + "\n"
            + json.dumps({"error": "runner died"})
            + "\n"
        )
        return httpx.Response(200, text=text)

    with pytest.raises(ModelCallError, match="runner died"):
        _model(Server(broken)).complete("p", params=PARAMS, seed=1)


def test_a_malformed_stream_line_is_a_model_call_error() -> None:
    def broken(body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(200, text="{not json\n")

    with pytest.raises(ModelCallError, match="malformed"):
        _model(Server(broken)).complete("p", params=PARAMS, seed=1)


def test_the_stream_waits_at_most_600_seconds_between_chunks() -> None:
    assert OLLAMA_TIMEOUT.read == 600.0
```

  Update the existing `test_request_shape_sets_only_seed_num_predict_and_num_ctx` to expect
  `"stream": True`. Existing tests whose `_failing(...)` handlers return a JSON body for
  `/api/chat` (the parametrized malformed cases) must still raise: those with a JSON object body
  now arrive as a one-line stream; adjust each `match` to what the streamed path reports and keep
  every case.

- [ ] **Step 3: Run them and see them fail.**
  Run: `uv run pytest tests/test_ollama.py -q`
  Expected: the new tests FAIL (`stream` absent, `OLLAMA_TIMEOUT.read` is 7200).

- [ ] **Step 4: Implement.** In `models.py`:
  - `OLLAMA_TIMEOUT = httpx2.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)`; reword
    its comment: a streamed answer's read timeout is the longest silence between chunks; ten
    minutes without a chunk is a hung server (R162).
  - `OllamaClient._send(self, method, path, body, *, stream=False)`: build
    `request = self._http.build_request(method, path, json=body)` and return
    `self._http.send(request, stream=stream)`.
  - `OllamaClient.post_stream(path, body)`: call `_send("POST", path, body, stream=True)` inside
    the same `httpx2.HTTPError` → `ModelCallError` wrapping as `_json`; on a non-success status
    read the body and raise as `_json` does; otherwise iterate `response.iter_lines()`, skip
    blank lines, `json.loads` each (a `ValueError` → `ModelCallError("malformed body from Ollama
    {path}: ...")`), a non-dict → the same "not a JSON object" error, a dict with an `"error"`
    key → `ModelCallError(f"error from Ollama {path}: {error}")`; always `response.close()` in a
    `finally`. Return the list.
  - `OllamaModel.converse`: send `"stream": True`; `chunks = self._client.post_stream(...)`;
    `final = chunks[-1] if chunks and chunks[-1].get("done") is True else None`; if `final` is
    None raise `ModelCallError("Ollama answer not finished normally (the stream ended without
    its final chunk)")`; join every chunk's `message.content` into the text; parse
    `{**final, "message": {"role": "assistant", "content": text}}` with
    `_parse(_ChatResponse, ..., "/api/chat")` and continue exactly as before (done_reason
    mapping, context-full check, `Completion`). Thinking chunks contribute nothing (R58).
  - Update the `OllamaModel` docstring: "Requests are streamed (R162); Ollama 0.24.0's
    non-streamed reply lost its end on some long gpt-oss generations (spec D14)."
  - `tests/conftest.py`: `guarded_ollama(self, method, path, body, *, stream=False)` passes
    `stream=stream` through.

- [ ] **Step 5: Run the file, then the gate.**
  Run: `uv run pytest tests/test_ollama.py -q` → PASS; then the four gate commands → PASS.

- [ ] **Step 6: Commit.**

```bash
git add src/denckring_bench/models.py tests/conftest.py tests/test_ollama.py
git commit -m "fix(ollama): stream replies; 0.24.0 lost long non-streamed answers (R162)"
```

### Task 2: The protocol and its defaults (R159, R160, R163)

**Files:**
- Create: `src/denckring_bench/data/protocol.toml`, `src/denckring_bench/protocol.py`
- Modify: `src/denckring_bench/cli.py` (`PROMPT_RESERVE` moves to `protocol.py`; `--max-tokens`
  default; `--think/--no-think`), `src/denckring_bench/models.py` (`DEFAULT_NUM_CTX`,
  `OllamaModel.connect(think: bool | None = None)`)
- Test: `tests/test_protocol.py` (new), `tests/test_ollama.py`

**Interfaces:**
- Produces: `protocol.PROTOCOL_VERSION: str` ("1"); `protocol.PROMPT_RESERVE: int` (1024);
  `protocol.Protocol` (frozen Pydantic: `version: str`, `max_tokens: int`,
  `anthropic_effort: str`, `ollama_think: bool`); `protocol.load() -> Protocol`;
  `protocol.departures(manifest: Manifest, chosen: Protocol | None = None) -> tuple[str, ...]`
  (empty when the run complies).

- [ ] **Step 1: Write the data file.**

```toml
# The run protocol (spec D14, R159): what every model is run at, so results compare. A new
# rule (a new provider's, a new budget) is a new version; never edit a version's values.
version = "1"
# Thinking and answer together, on every backend.
max_tokens = 32000
# Anthropic's effort.
anthropic_effort = "high"
# Ollama: think on for a model that reports the thinking capability.
ollama_think = true
```

- [ ] **Step 2: Write the failing tests** in `tests/test_protocol.py`. Build manifests by
  loading a fake run (as `tests/test_headline.py`'s `_fake_path` does: `CliRunner` with
  `run --fake --seed 1 --suite vigilance --out ...`, then `RunResult.load`) and
  `model_copy(update=...)` the `sampling` and `backend` fields:

```python
def test_the_shipped_protocol_is_version_1() -> None:
    p = load()
    assert (p.version, p.max_tokens, p.anthropic_effort, p.ollama_think) == (
        "1",
        32000,
        "high",
        True,
    )
    assert PROTOCOL_VERSION == p.version


def test_a_sonnet_run_at_32000_and_high_complies(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": ANTHROPIC_BACKEND,
            "sampling": SamplingParams(max_tokens=32000, effort="high"),
        }
    )
    assert departures(m) == ()


def test_a_local_run_at_16000_departs(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": _ollama(think=True, caps=["thinking"]),
            "sampling": SamplingParams(max_tokens=16000),
        }
    )
    assert departures(m) == ("max_tokens 16000, not 32000",)


def test_think_off_on_a_thinking_model_departs(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": _ollama(think=False, caps=["thinking"]),
            "sampling": SamplingParams(max_tokens=32000),
        }
    )
    assert departures(m) == ("think off, not on",)


def test_a_model_that_cannot_think_complies_without_think(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": _ollama(think=None, caps=["completion"]),
            "sampling": SamplingParams(max_tokens=32000),
        }
    )
    assert departures(m) == ()


def test_another_effort_departs(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": ANTHROPIC_BACKEND,
            "sampling": SamplingParams(max_tokens=32000, effort="max"),
        }
    )
    assert departures(m) == ("effort max, not high",)


def test_a_context_that_can_fill_departs(manifest: Manifest) -> None:
    m = manifest.model_copy(
        update={
            "backend": _ollama(think=True, caps=["thinking"], num_ctx=32768),
            "sampling": SamplingParams(max_tokens=32000),
        }
    )
    assert departures(m) == ("num_ctx 32768, below 33024",)
```

  `_ollama(think, caps, num_ctx=40960)` builds `Backend(name="ollama", seeded=True,
  ollama=OllamaInfo(...))` with plausible fixed values for the other fields (copy the shape from
  `tests/test_ollama.py`'s connect test). Also add to `tests/test_ollama.py`:

```python
def test_think_defaults_to_on_for_a_thinking_model() -> None:
    server = Server()
    model = OllamaModel.connect(THINKER, client=server.client(), num_ctx=4096)
    assert model.info.think is True


def test_think_defaults_to_unsent_for_a_model_that_cannot_think() -> None:
    server = Server()
    model = OllamaModel.connect(PLAIN, client=server.client(), num_ctx=4096)
    model.complete("p", params=PARAMS, seed=1)
    assert model.info.think is None and "think" not in server.chats[-1]
```

  (`PLAIN` is the existing non-thinking model name in that file; use whichever constant names it.)
  And a CLI test: a fake run's manifest records `sampling.max_tokens == 32000`.

- [ ] **Step 3: Run and see them fail.** `uv run pytest tests/test_protocol.py tests/test_ollama.py -q`
  → FAIL (module missing; think default False).

- [ ] **Step 4: Implement.**
  - `protocol.py`: module docstring citing D14/R159-R160; `PROMPT_RESERVE = 1024` with the
    comment moved from `cli.py`; `PROTOCOL_VERSION = "1"`; `class Protocol(BaseModel)` frozen,
    `extra="forbid"`; `load()` reads `data_dir().joinpath("protocol.toml")` with `tomllib`,
    wrapping errors in `MalformedTemplateFile` as `headline.load_set` does; `departures`:

```python
def departures(manifest: Manifest, chosen: Protocol | None = None) -> tuple[str, ...]:
    """How `manifest`'s recorded settings differ from the protocol (R160); empty when the run
    complies. Read from fields every run has recorded, so a run made before the protocol is
    judged by what it ran at."""
    p = chosen or load()
    found: list[str] = []
    budget = manifest.sampling.max_tokens
    if budget != p.max_tokens:
        found.append(f"max_tokens {budget}, not {p.max_tokens}")
    if manifest.backend.name == "anthropic" and manifest.sampling.effort != p.anthropic_effort:
        found.append(f"effort {manifest.sampling.effort}, not {p.anthropic_effort}")
    info = manifest.backend.ollama
    if manifest.backend.name == "ollama" and info is not None:
        if p.ollama_think and "thinking" in info.capabilities and info.think is not True:
            found.append("think off, not on")
        floor = budget + PROMPT_RESERVE
        if info.num_ctx < floor:
            found.append(f"num_ctx {info.num_ctx}, below {floor}")
    return tuple(found)
```

    (Check `Manifest`'s attribute names for sampling/backend with `grep -n "sampling\|backend"
    src/denckring_bench/manifest.py` and use the real ones.)
  - `models.py`: `DEFAULT_NUM_CTX = 40960`, comment: room for protocol "1"'s 32000 plus the
    prompt and a turns conversation's history; fits gpt-oss 20b on a 16 GB GPU (spec D14).
    `connect(..., think: bool | None = None, ...)`: `None` means on when the model can think
    (R159); `True` without the capability still raises `OllamaSetupError`; record
    `think=(thinks if think is None else think) if thinks else None`.
  - `cli.py`: import `PROMPT_RESERVE` from `protocol`; `max_tokens` default 32000 with help
    "thinking and answer together (default: protocol 1's 32000)"; `think` becomes
    `Annotated[bool | None, typer.Option("--think/--no-think", help="Ollama only: on by default
    for a model with the thinking capability (protocol 1); --no-think turns it off.")] = None`;
    the not-local guard rejects `think is not None`; `_connect_ollama(..., think: bool | None, ...)`.
  - Fix any existing test that relied on the 16000 default or `think=False` default
    (`grep -rn "16000\|think=False\|num_ctx 32768\|32768" tests`), keeping what each test asserts.

- [ ] **Step 5: Gate.** All four commands PASS.

- [ ] **Step 6: Commit.**

```bash
git add src/denckring_bench/protocol.py src/denckring_bench/data/protocol.toml src/denckring_bench/cli.py src/denckring_bench/models.py tests/test_protocol.py tests/test_ollama.py
git commit -m "feat(protocol): run protocol 1, its defaults and departures (R159, R160)"
```

  (Add any other test file you had to touch to the `git add`.)

### Task 3: The headline bound to the protocol (R161)

**Files:**
- Modify: `src/denckring_bench/pooling.py` (`PooledSuite`), `src/denckring_bench/headline.py`
  (`HeadlineSet.protocol`, `Headline.off_protocol`, `headline()`), `src/denckring_bench/cli.py`
  (`_pooled_line`, `_headline_line`)
- Test: `tests/test_pooling.py`, `tests/test_headline.py`

**Interfaces:**
- Consumes: `protocol.departures`, `protocol.PROTOCOL_VERSION`.
- Produces: `PooledSuite.backend: str` (the runs' `backend.name`) and
  `PooledSuite.departures: tuple[str, ...]` (of the first run's manifest; seeds already share
  sampling and backend, `_check`). `HeadlineSet.protocol: str | None = None`.
  `Headline.off_protocol: tuple[str, ...] = ()`.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/test_headline.py
def test_versions_before_3_are_unbound_and_3_needs_a_protocol() -> None:
    for version in ("0", "1", "2"):
        assert HeadlineSet.model_validate(HISTORY[version]).protocol is None
    with pytest.raises(ValueError, match="protocol"):
        HeadlineSet(
            version="3", provisional=False, suites={"vigilance": FP}, reference_models=("a", "b")
        )
    with pytest.raises(ValueError, match="protocol"):
        HeadlineSet(
            version="3",
            provisional=False,
            suites={"vigilance": FP},
            reference_models=("a", "b"),
            protocol="9",
        )


def test_an_off_protocol_suite_gets_no_headline() -> None:
    chosen = _set("vigilance").model_copy(update={"protocol": "1"})
    off = _pooled("m", "vigilance", 0.5).model_copy(
        update={"departures": ("max_tokens 16000, not 32000",)}
    )
    h = headline("m", [off], chosen)
    assert h.mean is None and h.off_protocol == ("vigilance",)


def test_an_unbound_set_ignores_departures() -> None:
    off = _pooled("m", "vigilance", 0.5).model_copy(
        update={"departures": ("max_tokens 16000, not 32000",)}
    )
    assert headline("m", [off], _set("vigilance")).mean == pytest.approx(0.5)


def test_report_prints_each_suites_protocol(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, 1, "m", "--suite", "vigilance")]
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    assert re.search(r"^vigilance seeds=1 .* protocol 1$", out.output, re.MULTILINE)
```

  `_pooled` in that file needs `backend="fake"` and `departures=()` passed. Also, in
  `tests/test_pooling.py`, pin that pooling a fake run gives `backend == "fake"` and
  `departures == ()`, and that a run made with `--max-tokens 16000` gives
  `("max_tokens 16000, not 32000",)`. And pin the headline line with an off-protocol suite:
  `"headline v3: none (off protocol: vigilance)"` (monkeypatch `load_set` to a v3 set with
  `protocol="1"` and pool a `--max-tokens 16000` fake run whose fingerprint the set records).

- [ ] **Step 2: Run and see them fail.** `uv run pytest tests/test_headline.py tests/test_pooling.py -q`.

- [ ] **Step 3: Implement.**
  - `PooledSuite`: add `backend: str` and `departures: tuple[str, ...]` with comments; set them
    in `_pool_group` from `runs[0].manifest`.
  - `HeadlineSet`: `protocol: str | None = None` (comment: the protocol a model's runs of every
    headline suite must comply with, R161; versions before "3" have none). In `_a_chosen_set`,
    after the version-0 branch: if `int(self.version) >= 3` and `self.protocol !=
    PROTOCOL_VERSION`, raise `ValueError(f'version "{self.version}" names protocol
    "{PROTOCOL_VERSION}" (R161)')`; if `int(self.version) < 3` and `self.protocol is not None`,
    raise `ValueError("versions before 3 have no protocol")`.
  - `headline()`: after `mismatched`, `off_protocol = tuple(label for label in chosen.suites if
    chosen.protocol is not None and label not in missing and label not in mismatched and
    own[label].departures)`; score only when all three are empty; pass `off_protocol` to
    `Headline`.
  - `_pooled_line`: append `f" protocol {PROTOCOL_VERSION}"` when `pooled.departures` is empty,
    else `f" off protocol {PROTOCOL_VERSION}: {'; '.join(pooled.departures)}"`.
  - `_headline_line`: add `("off protocol", scored.off_protocol)` to the reasons.
  - `headline.toml`'s header comment: add one line, "From version 3, `protocol` names the run
    protocol (spec D14, R161) every headline run must comply with."

- [ ] **Step 4: Gate.** All four PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/denckring_bench/pooling.py src/denckring_bench/headline.py src/denckring_bench/cli.py src/denckring_bench/data/headline.toml tests/test_headline.py tests/test_pooling.py
git commit -m "feat(headline): bind headline sets to the run protocol from version 3 (R161)"
```

### Task 4: Per-provider exclusions (R164)

**Files:**
- Create: `src/denckring_bench/data/exclusions.toml`, `src/denckring_bench/exclusions.py`
- Modify: `src/denckring_bench/pooling.py` (`label_of`), `src/denckring_bench/cli.py` (run's
  `--allow-excluded`, report's "not run" lines), `src/denckring_bench/headline.py` (validator)
- Test: `tests/test_exclusions.py` (new)

**Interfaces:**
- Consumes: `PooledSuite.backend` (Task 3), `pooling.SUITE_LABELS`.
- Produces: `exclusions.load() -> dict[str, dict[str, str]]` (backend → label → reason);
  `exclusions.reason(backend: str, label: str) -> str | None`;
  `pooling.label_of(suite: str | None, level: str, compose: int | None, ladder: str | None) -> str`
  (what `suite_label` now delegates to).

- [ ] **Step 1: Write the data file.**

```toml
# Suites a provider refuses, per backend (spec D14, R164): `run` refuses them on that backend
# without --allow-excluded, `report` says they were not run, and no headline set holds one.
# Each value is the reason `report` prints.
[anthropic]
positions = "refused by the provider's classifier (D13: 27 of 40 on the v2 targets, 4 of 12 on v3)"
transforms-easy = "refused by the provider's classifier (D9, R155)"
transforms-hard = "refused by the provider's classifier (D9, R155)"
```

- [ ] **Step 2: Write the failing tests** in `tests/test_exclusions.py`:

```python
def test_the_shipped_exclusions() -> None:
    assert set(load()) == {"anthropic"}
    assert set(load()["anthropic"]) == {"positions", "transforms-easy", "transforms-hard"}
    assert reason("anthropic", "vigilance") is None and reason("ollama", "positions") is None


def test_every_excluded_label_and_backend_is_known() -> None:
    for backend, labels in load().items():
        assert backend in get_args(Backend.model_fields["name"].annotation)
        assert set(labels) <= SUITE_LABELS


def test_run_refuses_an_excluded_suite_on_its_backend(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    result = CliRunner().invoke(
        app, ["run", "--seed", "1", "--suite", "positions", "--n", "1", "--out", str(out)]
    )
    assert result.exit_code == 2 and "excluded on anthropic" in result.output
    assert not out.exists()


def test_a_headline_set_cannot_hold_an_excluded_suite() -> None:
    with pytest.raises(ValueError, match="excluded"):
        HeadlineSet(
            version="3",
            provisional=False,
            suites={"positions": "0123456789abcdef"},
            reference_models=("a", "b"),
            protocol="1",
        )


def _run_file(tmp_path: Path, model: str, backend: Backend, *args: str) -> Path:
    """A fake run of `args`, its manifest rewritten to `model` on `backend`."""
    out = tmp_path / f"{model}-{'-'.join(args)}.json"
    result = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", *args, "--n", "1", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    loaded = RunResult.load(out)
    manifest = loaded.manifest.model_copy(update={"model_id": model, "backend": backend})
    out.write_text(
        loaded.model_copy(update={"manifest": manifest}).model_dump_json(), encoding="utf-8"
    )
    return out


def test_report_names_excluded_suites_a_model_has_no_result_for(tmp_path: Path) -> None:
    path = _run_file(tmp_path, "sonnet", ANTHROPIC_BACKEND, "--suite", "vigilance")
    out = CliRunner().invoke(app, ["report", str(path)])
    assert out.exit_code == 0, out.output
    lines = out.output.splitlines()
    assert (
        "positions: not run on anthropic, refused by the provider's classifier "
        "(D13: 27 of 40 on the v2 targets, 4 of 12 on v3)"
    ) in lines
    assert (
        "transforms-easy: not run on anthropic, refused by the provider's classifier "
        "(D9, R155)" in lines
    )


def test_a_fake_backend_has_no_not_run_lines(tmp_path: Path) -> None:
    path = _run_file(tmp_path, "m", FAKE_BACKEND, "--suite", "vigilance")
    out = CliRunner().invoke(app, ["report", str(path)])
    assert "not run on" not in out.output


def test_an_allowed_excluded_run_pools_like_any_other(tmp_path: Path) -> None:
    path = _run_file(tmp_path, "sonnet", ANTHROPIC_BACKEND, "--suite", "positions")
    out = CliRunner().invoke(app, ["report", str(path)])
    assert out.exit_code == 0, out.output
    assert re.search(r"^positions seeds=1 ", out.output, re.MULTILINE)
    assert "positions: not run" not in out.output
```

  (A fake run is never refused, since `fake` has no exclusions; that is how `_run_file` makes
  an anthropic positions file.) The run-refusal
  test must not reach the network: the refusal happens before any model is built (check with the
  conftest guard — it would fail the test if a call went out). Also pin `label_of` against
  `suite_label` for every manifest shape `tests/test_pooling.py` already builds.

- [ ] **Step 3: Run and see them fail.** `uv run pytest tests/test_exclusions.py -q`.

- [ ] **Step 4: Implement.**
  - `exclusions.py`: docstring citing D14/R164; `load()` reads and validates the TOML (backend
    names from `Backend`'s literal, labels in `SUITE_LABELS`, values non-empty strings;
    `MalformedTemplateFile` on error), cached with `functools.cache`; `reason()`.
  - `pooling.label_of(...)`: the body of `suite_label` on plain values; `suite_label(manifest)`
    calls it.
  - `cli.run`: option `allow_excluded: Annotated[bool, typer.Option(help="Run a suite excluded on
    this backend (spec D14, R164), as a probe.")] = False`. After the suite/level/compose/ladder
    checks, when not `fake`: `label = pooling.label_of(...)`; `why =
    exclusions.reason(_backend(backend), label)`; if `why and not allow_excluded`: raise
    `typer.BadParameter(f"{label} is excluded on {backend}: {why}; --allow-excluded runs it as a
    probe", param_hint="--suite")`.
  - `cli.report`: after a model's pooled lines and before its headline line, for each `label,
    why` in `exclusions.load().get(backend, {})` (backend = that model's pooled suites'
    `backend`; if they differ, use each one's) not among the model's pooled labels, echo
    `f"{label}: not run on {backend}, {why}"`.
  - `HeadlineSet._a_chosen_set`: refuse a suite that `exclusions.reason(b, label)` names for any
    backend `b`: `ValueError(f"{label}: excluded on {b} (R164)")`.

- [ ] **Step 5: Gate.** All four PASS.

- [ ] **Step 6: Commit.**

```bash
git add src/denckring_bench/exclusions.py src/denckring_bench/data/exclusions.toml src/denckring_bench/pooling.py src/denckring_bench/cli.py src/denckring_bench/headline.py tests/test_exclusions.py
git commit -m "feat(exclusions): suites refused per provider, refused by run, named by report (R164)"
```

### Task 5: Reruns under protocol 1 and headline version 3 (R165; operations, controller)

Not a subagent task: local compute only, run by the controller after Tasks 1-4 merge.

- [ ] **Step 1:** Update `CLAUDE.md` (the "Upstream dependency" or a new short "Run protocol"
  paragraph): protocol file, `PROTOCOL_VERSION`, exclusions file, and that a headline from v3 on
  needs protocol-compliant runs. Commit.
- [ ] **Step 2:** `runs/power-local-p1.sh` (git-ignored), from a clean tree: gemma4 and gpt-oss
  (`--think` now default), seeds 1-3, shapes constraints-hard, lipograms, lipograms-length,
  vigilance, chronogram, turns at the R152 sizes, default `--max-tokens`/`--num-ctx`, outputs
  `runs/p1-<model>-<label>-seed<s>.json`, memory-capped and resumable like
  `runs/power-local.sh`. An output whose records hold a connection error (`ConnectError`,
  `RemoteProtocolError`: the server, not the model) is set aside as `.connfail` and its lane
  stops, to be rerun. Detached; wait for `ALL DONE`.
- [ ] **Step 3:** `uv run denckring-bench report runs/p1-*-seed?.json runs/power-sonnet-*-seed?.json
  --criterion --out runs/report-p1.json`. Confirm every pooled line says `protocol 1`.
- [ ] **Step 4:** Headline version "3": the suites the criterion enters, their fingerprints,
  the three reference models, `protocol = "1"`, `provisional = false`; bump
  `HEADLINE_VERSION`, append `HISTORY["3"]`; record the runs in spec D14 ("Validation, protocol
  runs"); update the roadmap; gate; commit.
