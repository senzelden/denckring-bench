# denckring-bench

An LLM constraints benchmark built on the [denckring](../denckring) checkers. The design lives in
`docs/specs/2026-09-07-constraints-benchmark-design.md`; its "Phase 1" section says what is built
and measured.

## Install

TEMPORARY: until the templated prompt hints are released, `denckring` is installed from a
sibling checkout. Clone it beside this repository on its `feature/hint-audit` branch (the
templated hints plus the 2026-09-29 hint audit), so that `../denckring` exists, then:

```bash
uv sync
uv run denckring-bench version
```

To reproduce a recorded run, check `../denckring` out at the commit its manifest records as
`upstream_source.git_head`.

## Use

```bash
uv run denckring-bench pool                                  # eligible rows, exclusions by reason
uv run denckring-bench run --fake --seed 1                   # offline, minted instances
uv run denckring-bench run --fake --fixture-params --seed 1  # offline, golden cases; pass@1 1.0
uv run denckring-bench run --seed 1                          # live: SPENDS MONEY
uv run denckring-bench run --fake --seed 1 --repair-rounds 2 # offline, with repair@k
```

A live run calls the Anthropic API once per instance (`ANTHROPIC_API_KEY`, via direnv). While
`denckring` comes from the sibling checkout it also needs `--allow-unreleased-upstream`; the
manifest then records that checkout's commit. Results are written to `runs/` unless `--out` is
given.

`--repair-rounds K` feeds each scored, unsatisfied answer's violations back up to K times and
reports `repair@0..K`. Each round is another API call per instance still unsatisfied, so a live
run can make up to `(1 + K)` times as many calls; the live run prints that range before it starts.
