# Power, refusals and a headline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement spec D13 (rulings R150–R158): a refusal rate, real-word positions targets,
a `report` command that pools runs over seeds, and a versioned headline chosen by a written
criterion; then run the local power runs and choose provisional headline version "1".

**Architecture:** Runs stay one seed each. A new module `pooling.py` loads run JSONs, checks
that a group differs only in per-run fields, concatenates their records and recomputes the
suite's own aggregates with the existing `from_records`. A new module `headline.py` reads the
versioned set in `data/headline.toml`, computes the equal-weight mean of strict pass@1 with a
seeded bootstrap (`stats.py`), and evaluates the selection criterion. `cli.py` gains `report`.

**Tech Stack:** Python ≥3.11, uv, Typer, Pydantic v2, pytest, mypy strict, ruff. No new
dependencies (the bootstrap uses `random.Random`).

**Spec:** `docs/specs/2026-09-07-constraints-benchmark-design.md`, section D13 (binding; read it
first). Roadmap: `docs/roadmap.md`.

## Global Constraints

- Gate, all four must pass before a task is done: `uv run pytest -q`,
  `uv run mypy --strict src tests`, `uv run ruff check .`, `uv run ruff format --check .`.
- Tests never call a paid API; `slow`, `gpu` and `live` markers stay deselected.
- Every commit ends with exactly one trailer `Assisted-by: Claude:<model-id>`; never
  `Co-Authored-By:` or `Claude-Session:`. Stage files by name.
- Snapshots are append-only (`tests/versioned_snapshot.py`): bump the version, then write; never
  rewrite a history entry.
- Editing `data/positions.en.toml` or `positions.constants()` bumps
  `prompts.POSITIONS_TEMPLATE_VERSION` (to "3"; a test pins it to the file's hash) and appends to
  `tests/data/positions-snapshot.json`.
- A pooled number means exactly what a run's number means: recompute with the existing
  `Aggregates.from_records`, never re-derive a rate by hand.
- Headline: equal-weight mean of strict pass@1, turns by conversation, 95% percentile bootstrap,
  10,000 resamples, generator seed 0 (R156). Criterion thresholds: refusal ≤ 0.10, best ≤ 0.85,
  some ≥ 0.15, two non-overlapping 95% Wilson intervals (R157).
- Line length 100; match the surrounding code's docstring density and naming.

## Review Focus

1. Runs of different models, suites, levels, ladders or sizes passed to one `report` call: they
   must be grouped apart, never pooled together (Task 3 test).
2. The same seed passed twice (the same file twice, or a rerun): refused, not double-counted
   (Task 3 test).
3. A model with a pooled result for only some headline suites: no headline number, the missing
   suites named (Task 4 test).
4. A pre-D13 result JSON (no `refusal_rate` in its aggregates) loaded by `report`: recomputed,
   not a validation error (Task 1 test).
5. A positions draw that would leave 1 or 2 letters to fill (no word that short): the drawer must
   never get stuck or overshoot 40 or 60 (Task 2 test over many seeds).

---

### Task 1: Refusal rate (R153)

**Files:**
- Modify: `src/denckring_bench/manifest.py` (`Aggregates`, around line 1305; `from_records`,
  around line 1465; `RECOMPUTED`, around line 1688)
- Modify: `src/denckring_bench/cli.py` (`_summary`, the line printing
  `extraction failure rate=…`, around line 913)
- Test: `tests/test_refusal_rate.py` (new)

**Interfaces:**
- Produces: `Aggregates.refusal_rate: float | None` = `extraction["refused"] / instances`
  (`None` with no instances), counted over the same records as `extraction_failure_rate`
  (answers, for turns).

- [ ] **Step 1: Write the failing tests**

Build records the way existing tests do (see `tests/test_positions.py::_run` and the fakes in
`src/denckring_bench/fakes.py`); a refused record has `extraction.status == "refused"`.

```python
def test_the_refusal_rate_is_refused_over_instances() -> None:
    records = [_record("refused"), _record("fenced"), _record("fenced"), _record("empty")]
    agg = Aggregates.from_records(records)
    assert agg.refusal_rate == 0.25
    assert agg.extraction_failure_rate == 0.5  # refusals still count there too


def test_no_instances_has_no_refusal_rate() -> None:
    assert Aggregates.from_records([]).refusal_rate is None


def test_a_result_written_before_the_refusal_rate_is_recomputed(tmp_path: Path) -> None:
    data = json.loads(_fake_run_json(tmp_path))  # any fake run's result JSON
    del data["aggregates"]["refusal_rate"]
    result = RunResult.model_validate(data)
    assert result.aggregates.refusal_rate == 0.0


def test_the_summary_prints_the_refusal_rate(tmp_path: Path) -> None:
    out = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", "--out", str(tmp_path / "r.json")]
    )
    assert "refusal rate=" in out.output
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_refusal_rate.py -q` — expected FAIL (`refusal_rate` missing).

- [ ] **Step 3: Implement**

In `Aggregates` add, beside `extraction_failure_rate`:

```python
    #: `refused / instances` (spec D13, R153): how much of a strict score is the provider's
    #: classifier. Refusals still count in `extraction_failure_rate`.
    refusal_rate: float | None = None
```

In `from_records` set `refusal_rate=_rate(statuses["refused"], len(records))` (the same
`records` and `statuses` the extraction-failure rate uses). Add `"refusal_rate"` to
`RECOMPUTED`. In `cli._summary` append ` refusal rate={_pct(agg.refusal_rate)}` after the
extraction-failure rate on the same line.

- [ ] **Step 4: Run the gate**; fix any test that pins the exact summary line or aggregate keys
  (update the expectation to include the new field; never drop the field).

- [ ] **Step 5: Commit** `feat(aggregates): refusal rate beside the extraction-failure rate (R153)`

---

### Task 2: Real-word positions targets (R154)

**Files:**
- Modify: `src/denckring_bench/positions.py` (`constants`, `draw_target`; new
  `target_word_pool`, `draw_target_words`)
- Modify: `src/denckring_bench/data/positions.en.toml` (both templates)
- Modify: `src/denckring_bench/templates.py` (`SUITE_PLACEHOLDERS["positions"]` gains
  `"target_words"`)
- Modify: `src/denckring_bench/prompts.py` (`_render_positions` states `target_words`;
  `POSITIONS_TEMPLATE_VERSION = "3"`)
- Modify: `tests/test_positions.py`, `tests/data/positions-snapshot.json` (append via
  `write_snapshot`), and the version-hash pin wherever it lives
- Modify: spec D11 §6's draw paragraph gets one sentence pointing to D13 R154; the module
  docstring's "The draw" paragraph is rewritten to the new draw.

**Interfaces:**
- Produces: `target_word_pool(lang: Lang) -> tuple[str, ...]` (sorted lexicon words spelled only
  with `shared_letters(lang)`); `draw_target_words(length: int, lang: Lang, seed: int) ->
  tuple[str, ...]` (words whose letters total exactly `length`; the 40-letter words are a prefix
  of the 60-letter words at the same seed); `draw_target(length, lang, seed) -> str` keeps its
  signature and returns `"".join(draw_target_words(...))`. The checker parameter `target` stays
  the letters; the template shows the words through the suite placeholder `{target_words}`.

- [ ] **Step 1: Write the failing tests** in `tests/test_positions.py` (replace
  `test_the_target_is_drawn_letter_by_letter_from_the_suites_generator` and adapt
  `test_the_draw_covers_the_shared_letters_and_varies_across_seeds`):

```python
@pytest.mark.parametrize("length", LENGTHS)
def test_the_target_is_pool_words_totalling_exactly_the_rung(length: int) -> None:
    pool = set(target_word_pool("en"))
    for seed in range(200):  # Review Focus 5: never stuck, never over
        words = draw_target_words(length, "en", seed)
        assert all(w in pool for w in words)
        assert sum(map(len, words)) == length
        assert draw_target(length, "en", seed) == "".join(words)


def test_the_40_rungs_words_are_the_60_rungs_prefix() -> None:
    for seed in range(50):
        short, long = draw_target_words(40, "en", seed), draw_target_words(60, "en", seed)
        assert long[: len(short)] == short


def test_the_pool_is_lexicon_words_of_shared_letters_with_contiguous_lengths() -> None:
    pool = target_word_pool("en")
    letters = set(shared_letters("en"))
    assert pool and all(set(w) <= letters for w in pool)
    lengths = sorted({len(w) for w in pool})
    assert lengths == list(range(lengths[0], lengths[-1] + 1))  # any remainder ≥ min is fillable


def test_the_prompt_names_the_words_and_spells_the_letters() -> None:
    instance = mint_positions("acrostic", 40, "en", 1)
    prompt = render_prompt(instance)
    words = draw_target_words(40, "en", 1)
    assert " ".join(words) in prompt
    assert show_spelled(str(instance.params["target"])) in prompt
```

Keep every other positions test (witness, pairing, gap, manifest) passing unchanged.

- [ ] **Step 2: Run** `uv run pytest tests/test_positions.py -q` — expected FAIL (names missing).

- [ ] **Step 3: Implement the draw**

```python
@cache
def target_word_pool(lang: Lang) -> tuple[str, ...]:
    """The everyday lexicon's words spelled only with `shared_letters`, sorted: what a target is
    drawn from (spec D13, R154)."""
    letters = set(shared_letters(lang))
    return tuple(sorted(w for w in lexicon(lang) if set(w) <= letters))


def _fill(rng: random.Random, total: int, by_length: dict[int, tuple[str, ...]]) -> list[str]:
    """Words drawn uniformly among those that fit, totalling exactly `total` letters: a word
    fits if it leaves nothing or at least the shortest word's length."""
    shortest = min(by_length)
    words: list[str] = []
    left = total
    while left:
        fits = [w for n, ws in by_length.items() if n == left or shortest <= left - n for w in ws]
        word = rng.choice(fits)
        words.append(word)
        left -= len(word)
    return words


def draw_target_words(length: int, lang: Lang, seed: int) -> tuple[str, ...]:
    """The target's words at the rung `length`: words totalling exactly `min(LENGTHS)` letters,
    then words totalling the next rung's remainder, so a shorter rung's words are the longer
    rung's prefix; `NoPositionsDraw` if the pool is empty."""
    pool = target_word_pool(lang)
    if not pool:
        raise NoPositionsDraw(f"no {lang} lexicon word is spelled with shared letters only")
    by_length: dict[int, tuple[str, ...]] = {}
    for word in pool:
        by_length.setdefault(len(word), ())
        by_length[len(word)] += (word,)
    rng = random.Random(positions_key(seed, lang))
    words: list[str] = []
    done = 0
    for rung in sorted(LENGTHS):
        words += _fill(rng, rung - done, by_length)
        done = rung
        if rung == length:
            return tuple(words)
    raise ValueError(f"a positions rung is one of {LENGTHS} letters, not {length}")
```

`draw_target` becomes `"".join(draw_target_words(length, lang, seed))`. In `constants()` change
`"draw"` to `"lexicon words spelled with shared letters, uniformly among those that fit, to
exactly each rung, one generator per seed"` and add `"pool_size": {"en": len(target_word_pool("en"))}`.
If the contiguity test fails for the real lexicon, restrict `_fill`'s fits to lengths that can
still complete (`left - n` reachable) rather than weakening the test.

- [ ] **Step 4: Template and rendering.** In both templates replace the final
  `"\n\nLetters: {target}"` with `"\n\nWords: {target_words}\nLetters: {target}"` and add one
  comment line saying `{target_words}` is a suite placeholder (the target's words, space-joined).
  Add `"target_words"` to `SUITE_PLACEHOLDERS["positions"]`; in `_render_positions` pass
  `stated={"words": ..., "target_words": " ".join(_target_words(instance))}` where
  `_target_words` redraws with the instance's seed and length and raises if
  `"".join(words) != instance.params["target"]` (a fixture or edited instance has no draw to
  show: refuse it loudly). Bump `POSITIONS_TEMPLATE_VERSION` to "3" and update the hash pin;
  run `uv run python -c "from tests.test_positions import write_snapshot; write_snapshot()"` to
  append the snapshot entry; check `git diff tests/data/positions-snapshot.json` only adds.

- [ ] **Step 5: Run the gate** (the template guards in `tests/test_templates.py` must pass:
  `{target_words}` is excused as a suite placeholder, not a checker parameter).

- [ ] **Step 6: Commit** `feat(positions): real-word targets, template v3 (R154)`

---

### Task 3: Pooling runs over seeds (R150)

**Files:**
- Create: `src/denckring_bench/pooling.py`
- Modify: `src/denckring_bench/cli.py` (new `report` command; reuse the suite summary helpers
  `_lipogram_summary`, `_vigilance_summary`, … which take an `Aggregates`)
- Test: `tests/test_pooling.py` (new)

**Interfaces:**
- Produces:

```python
class IncompatibleRuns(ValueError): ...

#: Manifest fields a run of another seed may differ in; everything else must match.
PER_RUN_FIELDS: frozenset[str]

def suite_label(manifest: Manifest) -> str:
    """`constraints-easy`, `compose2-hard`, `transforms-easy`, `lipograms`,
    `lipograms-length`, `chronogram`, `vigilance`, `turns`, `positions`."""

def strict_units(records: list[InstanceRecord]) -> list[bool]:
    """One verdict per headline unit (an instance; a conversation for turns), unscored counted
    as failed: its mean is the run's `pass_at_1_strict` (turns: `conversations.pass_at_1_strict`)."""

class PooledSuite(BaseModel):  # frozen
    model_id: str
    label: str
    seeds: tuple[int, ...]
    aggregates: Aggregates
    units: list[bool]
    strict: float | None
    strict_low: float | None
    strict_high: float | None
    per_seed_strict: dict[int, float | None]

def pool(results: list[RunResult]) -> list[PooledSuite]:
    """Group by (model_id, suite_label); refuse a group whose manifests differ outside
    PER_RUN_FIELDS or that repeats a seed (`IncompatibleRuns`); pool each group."""

def load(paths: list[Path]) -> list[RunResult]
```

`strict_units` lives in `pooling.py` but must agree with `manifest.py`; if `manifest.py` already
has a per-record pass helper (`_failed`, `passed`), make the one it needs public rather than
duplicating the rule.

- [ ] **Step 1: Write the failing tests.** Produce real result files with the fake backend
  (`run --fake --seed N --out …`, plus `--suite` variants as the existing CLI tests do):

```python
def test_strict_units_mean_is_the_runs_strict_pass_rate(tmp_path: Path) -> None:
    for args in (["--suite", "vigilance"], ["--suite", "turns"], []):
        result = _fake(tmp_path, 1, *args)
        units = strict_units(result.records)
        expected = (
            result.aggregates.turns.conversations.pass_at_1_strict
            if result.manifest.suite == "turns"
            else result.aggregates.pass_at_1_strict
        )
        assert sum(units) / len(units) == expected


def test_two_seeds_pool_into_one_suite_with_both_records(tmp_path: Path) -> None:
    a, b = _fake(tmp_path, 1, "--suite", "vigilance"), _fake(tmp_path, 2, "--suite", "vigilance")
    [pooled] = pool([a, b])
    assert pooled.seeds == (1, 2)
    assert pooled.aggregates == Aggregates.from_records([*a.records, *b.records])
    assert set(pooled.per_seed_strict) == {1, 2}


def test_only_per_run_fields_differ_between_seeds(tmp_path: Path) -> None:
    a, b = _fake(tmp_path, 1), _fake(tmp_path, 2)
    diff = {k for k, v in a.manifest.model_dump().items() if b.manifest.model_dump()[k] != v}
    assert diff <= PER_RUN_FIELDS


def test_a_repeated_seed_is_refused(tmp_path: Path) -> None:  # Review Focus 2
    a = _fake(tmp_path, 1)
    with pytest.raises(IncompatibleRuns, match="seed 1"):
        pool([a, a])


def test_different_suites_and_levels_are_grouped_apart(tmp_path: Path) -> None:  # Focus 1
    runs = [
        _fake(tmp_path, 1),
        _fake(tmp_path, 1, "--level", "hard"),
        _fake(tmp_path, 1, "--suite", "vigilance"),
    ]
    assert sorted(p.label for p in pool(runs)) == [
        "constraints-easy",
        "constraints-hard",
        "vigilance",
    ]


def test_a_different_size_in_one_group_is_refused(tmp_path: Path) -> None:
    a, b = _fake(tmp_path, 1, "--n", "1"), _fake(tmp_path, 2, "--n", "2")
    with pytest.raises(IncompatibleRuns, match="n"):
        pool([a, b])


def test_report_prints_each_suite_and_the_seed_spread(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, s, "--suite", "vigilance") for s in (1, 2)]
    out = CliRunner().invoke(app, ["report", *map(str, paths)])
    assert out.exit_code == 0
    assert "vigilance" in out.output and "seeds=1,2" in out.output


def test_report_refuses_incompatible_runs_with_exit_2(tmp_path: Path) -> None:
    path = _fake_path(tmp_path, 1)
    out = CliRunner().invoke(app, ["report", str(path), str(path)])
    assert out.exit_code == 2 and "seed 1" in out.output
```

`PER_RUN_FIELDS` starts as `{"seed", "started_at"}`; the third test tells you what else a second
seed changes. Add a field only if it is genuinely per run (a timestamp, a digest of records),
never to make a real difference pass.

- [ ] **Step 2: Run** `uv run pytest tests/test_pooling.py -q` — expected FAIL (module missing).

- [ ] **Step 3: Implement `pooling.py`** (strict Wilson via `stats.wilson_interval(sum(units),
  len(units))`; `per_seed_strict` from each run's own `strict_units`; label from
  `manifest.suite`, `level`, `compose`, `ladder`, treating `suite` `None` and `"constraints"`
  alike). Write the `report` command: `report PATHS... [--out FILE]`, printing per model one
  header line `model=<id>` then per suite
  `<label> seeds=<s,..> units=<n> strict=<p> (<low>-<high>) per seed: 1=<p> 2=<p> refusal rate=<p> truncated=<n>`,
  then the suite's existing summary helper with the pooled `Aggregates`; `--out` writes
  `{"pooled": [PooledSuite...]}` as JSON. `IncompatibleRuns` → message on stderr and exit 2.

- [ ] **Step 4: Run the gate.**

- [ ] **Step 5: Commit** `feat(report): pool runs over seeds (R150)`

---

### Task 4: Headline and selection criterion (R156–R158)

**Files:**
- Create: `src/denckring_bench/headline.py`, `src/denckring_bench/data/headline.toml`
- Modify: `src/denckring_bench/stats.py` (`bootstrap_mean_interval`)
- Modify: `src/denckring_bench/cli.py` (`report` prints the headline; `--criterion` flag)
- Test: `tests/test_headline.py` (new)

**Interfaces:**
- Consumes: `PooledSuite`, `pool` from Task 3; `Aggregates.refusal_rate` from Task 1.
- Produces:

```python
# stats.py
def bootstrap_mean_interval(
    units: Mapping[str, Sequence[bool]], resamples: int = 10_000, seed: int = 0,
    confidence: float = CONFIDENCE,
) -> tuple[float, float] | None:
    """Percentile interval on the equal-weight mean of per-group pass rates, resampling each
    group's units independently with `random.Random(seed)`; `None` if any group is empty."""

# headline.py
class HeadlineSet(BaseModel):  # frozen
    version: str
    provisional: bool
    suites: tuple[str, ...]          # suite labels
    reference_models: tuple[str, ...]

def load_set() -> HeadlineSet                # reads data/headline.toml

class Headline(BaseModel):  # frozen
    model_id: str
    version: str
    provisional: bool
    mean: float | None
    low: float | None
    high: float | None
    missing: tuple[str, ...]          # headline suites with no pooled result for this model

def headline(model_id: str, pooled: list[PooledSuite], chosen: HeadlineSet) -> Headline

class Verdict(BaseModel):  # frozen
    label: str
    refusal_ok: bool
    headroom_ok: bool
    floor_ok: bool
    separates: bool
    @property
    def enters(self) -> bool: ...    # all four

def criterion(pooled: list[PooledSuite]) -> list[Verdict]   # one per label pooled for ≥2 models
```

`data/headline.toml` starts as:

```toml
# The benchmark's headline set (spec D13, R156-R158): the suites whose strict pass@1 the
# headline averages. Chosen by `denckring-bench report --criterion` on the reference models'
# pooled power runs, never by hand. A new set is a new version; never edit a version's suites.
version = "0"
provisional = true
suites = []
reference_models = []
```

- [ ] **Step 1: Write the failing tests**

```python
def test_bootstrap_is_reproducible_and_brackets_the_mean() -> None:
    units = {"a": [True] * 30 + [False] * 70, "b": [True] * 60 + [False] * 40}
    first = bootstrap_mean_interval(units)
    assert first == bootstrap_mean_interval(units)
    assert first is not None and first[0] < 0.45 < first[1]


def test_bootstrap_narrows_with_more_units() -> None:
    small = bootstrap_mean_interval({"a": [True, False] * 10})
    large = bootstrap_mean_interval({"a": [True, False] * 500})
    assert small and large and (large[1] - large[0]) < (small[1] - small[0])


def test_an_empty_group_has_no_interval() -> None:
    assert bootstrap_mean_interval({"a": [True], "b": []}) is None


def test_the_headline_is_the_mean_of_the_sets_suites_only() -> None:
    chosen = HeadlineSet(version="1", provisional=True, suites=("x", "y"), reference_models=())
    pooled = [_pooled("m", "x", 0.2), _pooled("m", "y", 0.6), _pooled("m", "z", 1.0)]
    h = headline("m", pooled, chosen)
    assert h.mean == pytest.approx(0.4) and h.missing == ()


def test_a_model_missing_a_headline_suite_gets_no_number() -> None:  # Review Focus 3
    chosen = HeadlineSet(version="1", provisional=True, suites=("x", "y"), reference_models=())
    h = headline("m", [_pooled("m", "x", 0.2)], chosen)
    assert h.mean is None and h.missing == ("y",)


def test_version_0_has_no_headline() -> None:
    assert load_set().suites == ()


@pytest.mark.parametrize(
    ("rates", "refusal", "clause"),
    [
        ({"a": 0.5, "b": 0.1}, 0.2, "refusal_ok"),  # a provider refuses > 10%
        ({"a": 0.95, "b": 0.6}, 0.0, "headroom_ok"),  # best > 0.85
        ({"a": 0.05, "b": 0.0}, 0.0, "floor_ok"),  # nobody reaches 0.15
        ({"a": 0.50, "b": 0.48}, 0.0, "separates"),  # intervals overlap
    ],
)
def test_each_clause_can_keep_a_suite_out(rates, refusal, clause) -> None:
    pooled = [
        _pooled(m, "s", r, n=100, refusal=refusal if m == "a" else 0.0) for m, r in rates.items()
    ]
    [verdict] = criterion(pooled)
    assert getattr(verdict, clause) is False and not verdict.enters


def test_a_separating_suite_with_headroom_enters() -> None:
    pooled = [_pooled("a", "s", 0.6, n=100), _pooled("b", "s", 0.1, n=100)]
    assert criterion(pooled)[0].enters
```

`_pooled(model, label, rate, n=100, refusal=0.0)` builds a `PooledSuite` with
`round(rate * n)` true units and an `Aggregates` whose `refusal_rate` is `refusal` (build the
`Aggregates` with `model_copy(update=...)` on any real one rather than hand-filling every field).

- [ ] **Step 2: Run** `uv run pytest tests/test_headline.py -q` — expected FAIL.

- [ ] **Step 3: Implement.** Separation uses each model's strict Wilson interval
  (`PooledSuite.strict_low/high`): some pair with `low_i > high_j`. Floor/headroom use
  `strict`. Refusal uses `aggregates.refusal_rate` (`None` counts as 0). In `report`, after each
  model's profile print `headline v<version>[ provisional]: <mean> (<low>-<high>)` or
  `headline v<version>: none (missing: …)` or, for version "0",
  `headline: not yet chosen (spec D13, R158)`. `--criterion` prints one line per label:
  `<label> refusal=<ok|NO> headroom=<ok|NO> floor=<ok|NO> separates=<ok|NO> -> enters|stays out`.

- [ ] **Step 4: Run the gate.** Add the new modules to `CLAUDE.md`'s description only if a
  maintainer would need them to keep the bench honest (one sentence on `headline.toml`'s
  versioning: a new set is a new version).

- [ ] **Step 5: Commit** `feat(headline): versioned headline set, bootstrap mean and criterion (R156-R158)`

---

### Task 5: Local power runs and headline v1 (operations, after Tasks 1–4 merge)

Not a code task; run by the controller, free (local Ollama), each run memory-capped.

- [ ] **Step 1:** Script `scratchpad/power-local.sh`: for model in `gpt-oss:20b --think` and
  `gemma4:e4b-it-q4_K_M --think`, seeds 1 2 3, the R152 sizes, each run under
  `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0`, output
  `runs/power-<model>-<label>-seed<s>.json`:
  `--n 1` (constraints easy, `--level hard`, `--compose 2`, `--compose 3`);
  `--suite lipograms --n 9`; `--suite lipograms --ladder length --n 9`;
  `--suite positions --n 9`; `--suite vigilance --n 6`; `--suite chronogram --n 18`;
  `--suite turns --n 10`. Check `ollama ps` idle first; gemma4 first (faster), so the design is
  exercised end to end early.
- [ ] **Step 2:** `uv run denckring-bench report runs/power-*.json --criterion --out
  runs/report-power.json`. Record the profile and the criterion table in the spec (D13,
  "Validation, local power runs").
- [ ] **Step 3:** Write headline version "1" (`provisional = true`, the suites that enter,
  `reference_models` the two local models), add a test pinning version "1"'s suites to the
  file, run the gate, commit.
- [ ] **Step 4:** Run the ~12-call Sonnet positions v3 probe (approved with D13 on 2026-10-07):
  `--suite positions --n 3 --seed 1`, key read once, and record its refusal rate in the spec.
  Then ask the user separately for the Sonnet power batch on the candidate suites (about
  300–400 calls per seed). Version "2" follows that batch (R158).
