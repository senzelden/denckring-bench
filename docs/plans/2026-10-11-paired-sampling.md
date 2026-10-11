# Paired model comparison and repeat sampling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compare two models on the instances they share, with a paired interval and test, and
let a run ask each instance K times so a score's sampling noise is measured.

**Architecture:** Each headline unit gets a stable key (the hash of its instance); pooling keeps
units keyed. A new `compare` module pairs two pooled subjects per suite and bootstraps the
difference by row clusters. `--samples K` repeats each planned instance K times in the run loop,
with a per-sample call seed; a unit's verdict becomes the mean of its samples.

**Tech Stack:** Python 3.11+, uv, Typer, Pydantic v2, pytest, mypy strict, ruff.

**Spec:** `docs/specs/2026-09-07-constraints-benchmark-design.md`, D16 (rulings R178-R180); it
builds on D15 (`model@level` subjects, R177), which is merged before this plan starts.

## Global Constraints

- Gate, all four must pass: `uv run pytest -q`, `uv run mypy --strict src tests`,
  `uv run ruff check .`, `uv run ruff format --check .`.
- Tests never reach the network or spend money (`tests/conftest.py` guards).
- K = 1 changes nothing: a run without `--samples` (or with `--samples 1`) writes exactly what it
  wrote before, its call seeds unchanged; older results load, pool and rewrite byte for byte.
- `samples` is not part of a suite's fingerprint; seeds pool only at one K.
- Bootstrap: 10000 resamples, a fixed `random.Random` seed per call so a report is reproducible
  (follow `stats.bootstrap_mean_interval`'s existing convention exactly).
- Commits: stage files by name; end each message with the single trailer
  `Assisted-by: Claude:<your model id>`. Never `Co-Authored-By:` or `Claude-Session:`.

## Review Focus

- Two subjects with no shared unit in a suite (different seeds) must print that suite as
  `no shared units`, not a difference of 0 or a crash — pinned in Task 2.
- A turns suite pairs whole conversations (one unit each), not answers — pinned in Task 2.
- `--samples 3` on a repair run: each sample is its own repair chain, and the record's `sample`
  index distinguishes them in the journal and the result — pinned in Task 3.
- A pooled suite whose seeds were run at different K must be refused by `pool` with a message
  naming `samples` — pinned in Task 3.
- `report --compare` naming a subject that is not in the given runs must exit 2 listing the
  subjects that are — pinned in Task 2.

---

### Task 1: Unit keys (R178)

**Files:**
- Modify: `src/denckring_bench/pooling.py` (`strict_units`, `PooledSuite`)
- Test: `tests/test_pooling.py`

**Interfaces:**
- Produces: `pooling.unit_key(record: InstanceRecord) -> str` — the first 16 hex digits of the
  SHA-256 of the record's instance canonical JSON (`instance.model_dump(mode="json")`,
  `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)`);
  `pooling.unit_row(record) -> str` — the cluster: `procedure_id` of an `Instance`, the joined
  component ids of a `Composite` (`"+".join(...)`); `PooledSuite.unit_keys: list[str]` and
  `PooledSuite.unit_rows: list[str]`, parallel to `units` (same order, same length).
- [ ] **Step 1: Failing tests:** two fake runs of one seed by two fake model ids give the same
  `unit_keys` in the same order; different seeds give disjoint keys; a turns run's keys are one
  per conversation and exclude controls (parallel to `units`); a composite's row joins its
  components.
- [ ] **Step 2: Run**; FAIL. **Step 3: Implement** (compute keys beside `strict_units`, from the
  same records it counts). **Step 4: Gate.**
- [ ] **Step 5: Commit**: `feat(pooling): keyed units and their rows (R178)`.

---

### Task 2: `report --compare A B` (R179)

**Files:**
- Create: `src/denckring_bench/compare.py`
- Modify: `src/denckring_bench/stats.py` (`cluster_bootstrap_interval`),
  `src/denckring_bench/cli.py` (`report --compare`)
- Test: `tests/test_compare.py`, `tests/test_stats.py`

**Interfaces:**
- Consumes: `PooledSuite.subject` (D15), `units`, `unit_keys`, `unit_rows`,
  `headline.HeadlineSet`, `stats.mcnemar_exact_p`.
- Produces:
  - `stats.cluster_bootstrap_interval(clusters: Sequence[Sequence[tuple[float, float]]], *,
    statistic: Callable[[list[tuple[float, float]]], float] | None = None) -> tuple[float, float] | None`
    — resamples clusters with replacement; the default statistic is the mean of `a - b` over the
    resampled pairs; `None` when there is no pair.
  - `compare.SuiteComparison` (frozen pydantic): `label`, `shared: int`, `only_a: int`,
    `only_b: int`, `a: float | None`, `b: float | None`, `difference: float | None`,
    `low: float | None`, `high: float | None`, `mcnemar_p: float | None` (only when every unit
    of both is 0/1), `discordant: tuple[int, int] | None` (`a` passes and `b` fails, and the
    reverse).
  - `compare.compare(a: str, b: str, pooled: list[PooledSuite]) -> list[SuiteComparison]`, one
    per label both subjects have, sorted by label.
  - `compare.headline_difference(comparisons, chosen: HeadlineSet) -> SuiteComparison | None`
    — label `headline v<version>`: the equal-weight mean of the chosen suites' differences, its
    interval from one bootstrap that resamples every chosen suite's row clusters in each
    replicate; `None` unless both subjects have every chosen suite with shared units.
  - CLI: `report RUN... --compare A B` prints, after the usual output, one line per suite:
    `compare A - B <label>: shared=N (only A=x, only B=y) A=.. B=.. difference=+0.052
    (-0.031..+0.140) McNemar p=0.21 (discordant 12/7)`, and the headline line; an unknown
    subject exits 2 listing the subjects present.
- [ ] **Step 1: Failing tests:** hand-built pooled suites with known keys: shared, only-A,
  only-B counts; the difference equals the mean paired difference; McNemar uses the discordant
  counts; a suite with no shared unit prints `no shared units`; turns pairs conversations; the
  bootstrap interval contains the point estimate and is reproducible (two calls equal); an
  unknown subject exits 2 with the list.
- [ ] **Step 2: Run**; FAIL. **Step 3: Implement.** **Step 4: Gate.**
- [ ] **Step 5: Commit**: `feat(report): paired comparison of two models (R179)`.

---

### Task 3: Repeat sampling (R180)

**Files:**
- Modify: `src/denckring_bench/run.py` (`run(..., samples: int = 1)`, the plan loop,
  `call_seed`, `CALL_SEED_RULE`), `src/denckring_bench/manifest.py` (`Manifest.samples`,
  `InstanceRecord.sample`), `src/denckring_bench/pooling.py` (units as sample means;
  `MODEL_FIELDS`-like exclusion of `samples` from the fingerprint), `src/denckring_bench/cli.py`
  (`--samples`, the planned-calls count, the variance line)
- Test: `tests/test_samples.py`

**Interfaces:**
- Produces:
  - `run(..., samples: int = 1)`; `Manifest.samples: int | None = None` (omitted when `None`,
    which means 1; written only when > 1); `InstanceRecord.sample: int | None = None` (omitted
    when `None`; 0..K-1 when K > 1).
  - `call_seed(instance, sample: int = 0) -> int`: sample 0 is today's seed; sample `s > 0` is
    `random.Random(f"sample:{base}:{s}").getrandbits(63)` with `base` today's seed.
    `CALL_SEED_RULE` gains the sentence "with --samples K, sample s > 0 of an instance is seeded
    with random.Random('sample:' + seed + ':' + s).getrandbits(63)" appended only to the rule
    string a K > 1 run records (keep the K = 1 rule text byte-identical:
    `CALL_SEED_RULE_SAMPLED` as a second constant).
  - `pooling`: `strict_units` returns one float per unit key (the mean of its samples' verdicts;
    1.0/0.0 at K = 1, so K = 1 results compare equal to today's bools); `PooledSuite.units:
    list[float]`; with any unit of more than one sample, `strict_low/high` come from
    `stats.cluster_bootstrap_interval` over units (each its own cluster) instead of Wilson;
    `PooledSuite.samples: int` (1 for old runs); `PooledSuite.sampling_share: float | None` —
    the sampling part of the units' variance (mean over units of `p(1 - p) K / (K - 1)`) over the
    total variance of the sample verdicts; `None` at K = 1.
  - Fingerprint: `samples` is excluded from `fingerprint` (add it to a `PRECISION_FIELDS` set
    beside `MODEL_FIELDS`, documented as "how precisely a suite was measured, not what it is");
    `_check` still refuses seeds at different K (it compares `samples`).
  - CLI: `--samples K` (`min=1`, default 1); the planned line multiplies calls by K; a K > 1
    pooled line adds `samples=K sampling share=0.34`.
- [ ] **Step 1: Failing tests:** a fake run at `--samples 3` records 3 records per instance with
  `sample` 0,1,2, sample 0's call seed equal to a K = 1 run's; a K = 1 run's JSON is
  byte-identical to one made before the change (reuse the existing reserialisation fixture and a
  fresh fake run compared with and without `samples=1`); pooled units are sample means; Wilson is
  replaced by the bootstrap at K > 1; `sampling_share` on a hand-built set (one unit always
  passing, one passing 1 of 2) equals the formula; seeds at K = 1 and K = 3 refuse to pool naming
  `samples`; the fingerprint of a K = 3 run equals the K = 1 run's; a turns run at K = 2 samples
  whole conversations; a repair run at K = 2 has two independent chains per instance.
- [ ] **Step 2: Run**; FAIL. **Step 3: Implement.** **Step 4: Gate.**
- [ ] **Step 5: Commit**: `feat(run): --samples K repeats each instance; sampling share (R180)`.

---

### Task 4: Docs

**Files:**
- Modify: `README.md` (`report --compare`, `--samples`), `CLAUDE.md` (one sentence each on unit
  keys, `compare.py`, and `samples` outside the fingerprint), `docs/roadmap.md` (workstream 1's
  repeat-sampling item and the statistics item done).
- [ ] **Step 1:** Update; **Step 2:** gate; **Step 3: Commit**:
  `docs: paired comparison and repeat sampling (D16)`.
