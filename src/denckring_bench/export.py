"""The published dataset (spec D21, R206-R208): `build` turns result files into rows, refusing any
run that is not part of the protocol 2 matrix, and `write` puts them in a new directory."""

import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any

from denckring_bench import charts, headline, outcomes, pooling, templates, upstream
from denckring_bench.manifest import (
    InstanceRecord,
    RunResult,
    bench_score,
    conversation_passed,
    passed,
)
from denckring_bench.mint import Instance
from denckring_bench.models import SERVER_STOP
from denckring_bench.reasoning import level_of
from denckring_bench.turns import is_control, is_conversation

#: The canary GUID the card carries, generated once; never change it.
CANARY = "76612939-b811-470e-bf6f-246555742787"


class ExportRefused(ValueError):
    """A set of runs that breaks a rule of R206; nothing is written."""


@dataclass(frozen=True)
class Dataset:
    """The three tables of the dataset, each a list of JSON-able rows in a fixed order."""

    answers: list[dict[str, Any]] = field(default_factory=list)
    runs: list[dict[str, Any]] = field(default_factory=list)
    headlines: list[dict[str, Any]] = field(default_factory=list)
    #: The bench commit the export ran at; the card's Reproduce block checks it out (R207).
    export_commit: str = ""


def _json(value: Any) -> str:
    """A nested field as one JSON string, so a column keeps a single type across rows (the
    nested shapes vary: R208 keeps them readable by a loader that needs one schema)."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _answer(record: InstanceRecord, index: int, context: dict[str, Any]) -> dict[str, Any]:
    """One record as an answers row. The answer, its tokens and latency are the first
    completion's (a repair or a later turn is another call; a conversation's `prompt` and `answer`
    are turn 1's); `is_control` and `sample` let the rows be regrouped into the headline's units
    (`pooling.sampled_units`: controls are not units, and the k-th record of each sample is a
    sample of the k-th unit); `passed_strict` is the headline's
    own verdict on the unit (a conversation's is over every turn)."""
    first = record.completion
    reports = record.reports
    if isinstance(record.instance, Instance) and is_conversation(record.instance):
        strict = conversation_passed(record)
    else:
        strict = passed(reports, record.length)
    stop = first.stop_reason if first is not None else None
    status = record.extraction.status if record.extraction is not None else None
    return {
        **context,
        "is_control": isinstance(record.instance, Instance) and is_control(record.instance),
        "sample": record.sample or 0,
        "unit_key": pooling.unit_key(record),
        "record_index": index,
        "instance": _json(record.instance.model_dump(mode="json")),
        "prompt": record.prompt,
        "answer": first.text if first is not None else None,
        "extraction_status": status,
        "passed": reports is not None and all(r.satisfied for r in reports),
        "passed_strict": strict,
        "score": None if reports is None else bench_score(reports, record.length),
        "violation_rules": sorted({v.rule for r in reports or [] for v in r.violations}),
        "length_met": None if record.length is None else record.length.met,
        "stop_reason": stop,
        "truncated": stop == "max_tokens",
        "refused": status == "refused",
        "error": record.error,
        "server_stop": record.error is not None and SERVER_STOP in record.error,
        "output_tokens": None if first is None else first.output_tokens,
        "thinking_tokens": None if first is None else first.thinking_tokens,
        "latency_s": None if first is None else first.latency_s,
    }


def _check_runs(paths: list[Path], results: list[RunResult]) -> None:
    """Refuse a run with no clean bench checkout, a repeated (subject, label, seed) and two
    files of one name (`raw/` keeps each by its name)."""
    names: dict[str, Path] = {}
    seen: dict[tuple[str, str, int], Path] = {}
    for path, result in zip(paths, results, strict=True):
        m = result.manifest
        if m.bench_source is None:
            raise ExportRefused(f"{path}: records no bench checkout (R206 needs a clean one)")
        if m.bench_source.dirty:
            raise ExportRefused(f"{path}: ran on a dirty checkout (R206 needs a clean one)")
        if path.name in names:
            raise ExportRefused(f"{path}: has the file name of {names[path.name]} (raw/ keeps one)")
        names[path.name] = path
        key = (pooling.subject_of(m.model_id, level_of(m)), pooling.suite_label(m), m.seed)
        if key in seen:
            raise ExportRefused(
                f"{path}: repeats {key[0]} {key[1]} seed {key[2]}, which {seen[key]} has (R206)"
            )
        seen[key] = path


def _check_suite(suite: pooling.PooledSuite, chosen: headline.HeadlineSet) -> None:
    """Refuse a pooled suite that is not one of `chosen`, at its fingerprint and protocol."""
    where = f"{suite.subject} {suite.label}"
    if suite.label not in chosen.suites:
        raise ExportRefused(f"{where}: not a suite of headline set {chosen.version} (R206)")
    recorded = chosen.suites[suite.label]
    if suite.fingerprint != recorded:
        raise ExportRefused(
            f"{where}: fingerprint {suite.fingerprint} is not the set's {recorded} (R206)"
        )
    if chosen.protocol is not None:
        found = headline._departures_under(suite, chosen.protocol)
        if found:
            raise ExportRefused(
                f"{where}: departs from protocol {chosen.protocol}: {'; '.join(found)} (R206)"
            )


def _headline_row(
    subject: str, lang: str, pooled: list[pooling.PooledSuite], chosen: headline.HeadlineSet
) -> dict[str, Any]:
    found = headline.headline(subject, pooled, chosen)
    if found.mean is None:
        raise ExportRefused(
            f"{subject} ({lang}): no complete headline under set {chosen.version}: "
            f"missing {list(found.missing)}, mismatched {list(found.mismatched)}, "
            f"off protocol {list(found.off_protocol)} (R206)"
        )
    own = {s.label: s for s in pooled if s.subject == subject}
    first = next(iter(own.values()))
    return {
        "model_id": first.model_id,
        "reasoning": first.level,
        "lang": lang,
        "headline_set": chosen.version,
        "protocol": chosen.protocol,
        "mean": found.mean,
        "low": found.low,
        "high": found.high,
        "suites": [
            {
                "suite": label,
                "fingerprint": own[label].fingerprint,
                "units": len(own[label].units),
                "strict_pass_at_1": own[label].strict,
                "low": own[label].strict_low,
                "high": own[label].strict_high,
                "seeds": list(own[label].seeds),
            }
            for label in chosen.suites
        ],
    }


def _headlines(pooled: list[pooling.PooledSuite]) -> list[dict[str, Any]]:
    """One row per model (and level) and language, after checking every pooled suite."""
    langs = sorted({pooling.label_lang(s.label) for s in pooled})
    rows: list[dict[str, Any]] = []
    for lang in langs:
        chosen = headline.load_set(lang)
        own = [s for s in pooled if pooling.label_lang(s.label) == lang]
        for suite in own:
            _check_suite(suite, chosen)
        for subject in dict.fromkeys(s.subject for s in own):
            rows.append(_headline_row(subject, lang, pooled, chosen))
    return rows


def _run_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return row["model_id"], row["reasoning"] or "", row["lang"], row["suite"], row["seed"]


def _record_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (*_run_key(row), row["record_index"])


def _export_commit(source: Callable[[], upstream.BenchSource | None] | None) -> str:
    """The commit this export runs at; refuse an unknown or dirty checkout (R207), since the
    card tells a reader to check it out and reproduce the numbers."""
    found = (source or upstream.bench_source)()
    if found is None:
        raise ExportRefused("this bench is no git checkout; export needs a clean one (R207)")
    if found.dirty:
        raise ExportRefused(
            f"the bench checkout at {found.git_head[:12]} is dirty; commit first (R207)"
        )
    return found.git_head


def build(
    paths: list[Path], source: Callable[[], upstream.BenchSource | None] | None = None
) -> Dataset:
    """Load `paths` and return the dataset, or raise `ExportRefused` naming the rule (R207).
    `source` is where the bench's own commit comes from (default `upstream.bench_source`)."""
    if not paths:
        raise ExportRefused("no runs given")
    export_commit = _export_commit(source)
    results: list[RunResult] = []
    for path in paths:
        try:
            results.append(RunResult.load(path))
        except (OSError, ValueError) as error:
            raise ExportRefused(f"{path}: cannot load: {error}") from error
    _check_runs(paths, results)
    try:
        pooled = pooling.pool(results)
    except pooling.IncompatibleRuns as error:
        raise ExportRefused(f"{error} (R206)") from error
    headlines = _headlines(pooled)
    answers: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for path, result in zip(paths, results, strict=True):
        m = result.manifest
        assert m.bench_source is not None  # `_check_runs`
        context = {
            "model_id": m.model_id,
            "reasoning": level_of(m),
            "lang": m.lang,
            "suite": pooling.suite_label(m),
            "seed": m.seed,
            "fingerprint": pooling.fingerprint(m),
            "run_file": path.name,
        }
        runs.append(
            {
                **context,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bench_commit": m.bench_source.git_head,
                "manifest": _json(m.model_dump(mode="json")),
                "aggregates": _json(result.aggregates.model_dump(mode="json")),
            }
        )
        answers += [_answer(r, i, context) for i, r in enumerate(result.records)]
    answers.sort(key=_record_key)
    runs.sort(key=_run_key)
    headlines.sort(key=lambda row: (row["model_id"], row["reasoning"] or "", row["lang"]))
    return Dataset(answers=answers, runs=runs, headlines=headlines, export_commit=export_commit)


def _size_category(count: int) -> str:
    """Hugging Face's `size_categories` bucket for `count` rows."""
    for bound, name in ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K")):
        if count < bound:
            return name
    for bound, name in ((1_000_000, "100K<n<1M"), (10_000_000, "1M<n<10M")):
        if count < bound:
            return name
    return "10M<n<100M"


def _cell(mean: float, low: float, high: float) -> str:
    return f"{mean:.3f} ({low:.3f}-{high:.3f})"


def _table(lang: str, rows: list[dict[str, Any]]) -> str:
    """One language's headline table, highest headline first (ties by model and level)."""
    rows = sorted(rows, key=lambda r: (-r["mean"], r["model_id"], r["reasoning"] or ""))
    labels = [s["suite"] for s in rows[0]["suites"]]
    head = ["Model", "Reasoning", "Headline", *labels]
    lines = [
        f"### {lang} (headline set {rows[0]['headline_set']}, protocol {rows[0]['protocol']})",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for row in rows:
        by_label = {s["suite"]: s for s in row["suites"]}
        cells = [
            row["model_id"],
            row["reasoning"] or "-",
            _cell(row["mean"], row["low"], row["high"]),
            *(
                _cell(s["strict_pass_at_1"], s["low"], s["high"])
                for s in (by_label[label] for label in labels)
            ),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def card(dataset: Dataset) -> str:
    """The dataset card (README.md, spec D21 R209): `data/results-card.md` with the counts, the
    headline tables and the outcome tables (R216, one each per language) and the bench commits
    filled in."""
    langs = sorted({row["lang"] for row in dataset.headlines})
    tables = "\n".join(
        _table(lang, [row for row in dataset.headlines if row["lang"] == lang]) for lang in langs
    )
    order = charts.model_order(dataset.headlines)
    shares = outcomes.breakdown(dataset.headlines, dataset.answers)
    outcome_tables = "\n".join(
        f"### {lang}\n\n" + outcomes.table(lang, shares, order) for lang in langs
    )
    commits = sorted({run["bench_commit"] for run in dataset.runs})
    levels = sorted({run["reasoning"] or "-" for run in dataset.runs})
    seeds = sorted({run["seed"] for run in dataset.runs})
    held = (
        f"runs at reasoning {_listed([f'`{v}`' for v in levels])}, "
        f"seeds {_listed([str(v) for v in seeds])}, "
        f"in {_listed([f'`{v}`' for v in langs])}"
    )
    text = templates.data_dir().joinpath("results-card.md").read_text(encoding="utf-8")
    return Template(text).substitute(
        size_category=_size_category(len(dataset.answers)),
        model_count=len({row["model_id"] for row in dataset.headlines}),
        answer_count=len(dataset.answers),
        run_count=len(dataset.runs),
        held=held,
        tables=tables,
        outcome_tables=outcome_tables,
        commits=", ".join(f"`{c}`" for c in commits),
        export_commit=dataset.export_commit,
        canary=CANARY,
    )


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)


def write(dataset: Dataset, paths: list[Path], out: Path) -> None:
    """Write `dataset` and a byte-for-byte copy of each of `paths` into the new directory `out`."""
    if out.exists():
        raise ExportRefused(f"{out} exists; move it aside or choose another --out")
    # Written beside `out` and renamed at the end, so a failure leaves nothing behind.
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    try:
        for name, rows in (
            ("answers.jsonl", dataset.answers),
            ("runs.jsonl", dataset.runs),
            ("headlines.jsonl", dataset.headlines),
        ):
            (work / name).write_bytes(_jsonl(rows).encode("utf-8"))
        # Drawn first: a refusal comes before the large copy of raw/.
        try:
            drawn = charts.draw_all(dataset.headlines, dataset.answers)
        except ValueError as error:
            raise ExportRefused(
                f"charts: {error} (the charts draw one row per model and language)"
            ) from error
        (work / "images").mkdir()
        for name, svg in drawn.items():
            (work / "images" / name).write_bytes(svg.encode("utf-8"))
        (work / "raw").mkdir()
        for path in paths:
            shutil.copyfile(path, work / "raw" / path.name)
        (work / "README.md").write_bytes(card(dataset).encode("utf-8"))
        work.chmod(0o755)
        work.rename(out)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
