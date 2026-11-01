"""The checker audit (spec D19, R198-R199): a fixed sample of real answers that a person judges
against their prompts, blind to the bench's verdict, and the agreement between the two.

`draw` takes the sample from stored runs: per language a quota, spread evenly over the
(suite, model) cells, each cell's share half answers the bench failed and half it passed where
it has both, so that both kinds of checker error are seen. The sample is balanced, not
representative: its agreement is not a population rate. Items a reader cannot judge by reading
(`UNREADABLE_ROWS`, and answers failed by the word floor alone) are dropped after numbering,
so the ids of the rest do not move (R200). `score` compares a reader's verdicts
with the bench's, before (`blind`) and after (`final`) the bench's verdict was shown.
"""

import random
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict

from denckring_bench.manifest import RunResult, passed
from denckring_bench.mint import Instance
from denckring_bench.pooling import suite_label, unit_key
from denckring_bench.turns import is_control, is_conversation

#: The seed `audit sample` draws with unless told otherwise.
AUDIT_SEED = 1

#: Rows whose verdict a person cannot reach by reading the answer (R200): it takes arithmetic
#: over the whole text (a chronogram's numeral sum, a pangrammatic window's letter count, a
#: belle absente line's 25 letters), tracking every adjacent letter pair (an eodermdrome) or
#: searching a long text for word pairs one letter apart (a paragram).
UNREADABLE_ROWS = frozenset(
    {"chronogram", "pangrammatic_window", "belle_absente", "eodermdrome", "paragram"}
)

Verdict = Literal["pass", "fail", "unsure"]


class Finding(BaseModel):
    """One violation the checker reported, as the reader is shown it after their blind
    verdict. `offset` is a code-point offset into the answer, when the rule has one."""

    model_config = ConfigDict(frozen=True)

    rule: str
    offset: int | None
    found: str | None
    expected: str | None
    note: str | None


class AuditItem(BaseModel):
    """One answer to judge: what the reader sees (`prompt`, `answer`), what is revealed after
    the blind verdict (`checker_passed`, `findings`, `words`, `floor`), and where it came from
    (`model_id`, `run_seed`, `key`), which the reader is never shown."""

    model_config = ConfigDict(frozen=True)

    id: str
    suite: str
    #: The row (`procedure_id`), never shown to the reader.
    row: str
    lang: str
    model_id: str
    run_seed: int
    key: str
    prompt: str
    answer: str
    checker_passed: bool
    findings: list[Finding]
    words: int | None
    floor: int | None


class ReaderVerdict(BaseModel):
    """A reader's judgement of one item: blind, then after the bench's verdict was shown."""

    model_config = ConfigDict(frozen=True)

    blind: Verdict
    final: Verdict
    note: str = ""


def candidates(result: RunResult) -> list[AuditItem]:
    """Every answer of `result` the checker judged, in record order, with an empty `id`.
    Unscored answers (refused, failed, cut off before a text) and conversations are left out:
    there is nothing on them to audit."""
    items = []
    for record in result.records:
        instance = record.instance
        if not isinstance(instance, Instance) or is_conversation(instance) or is_control(instance):
            continue
        reports = record.reports
        if reports is None or record.extraction is None or record.extraction.text is None:
            continue
        findings = [
            Finding(rule=v.rule, offset=v.offset, found=v.found, expected=v.expected, note=v.note)
            for report in reports
            for v in report.violations
        ]
        items.append(
            AuditItem(
                id="",
                suite=suite_label(result.manifest),
                row=instance.procedure_id,
                lang=instance.lang,
                model_id=result.manifest.model_id,
                run_seed=result.manifest.seed,
                key=unit_key(record),
                prompt=record.prompt,
                answer=record.extraction.text,
                checker_passed=passed(record.report, record.length),
                findings=findings,
                words=None if record.length is None else record.length.words,
                floor=None if record.length is None else record.length.floor,
            )
        )
    return items


def _take(cell: list[AuditItem], quota: int, rng: random.Random) -> list[AuditItem]:
    """`quota` items of one cell: half failed by the bench (the odd one too), half passed,
    the other kind filling in where one runs short."""
    ordered = sorted(cell, key=lambda i: (i.key, i.run_seed))
    failed = [i for i in ordered if not i.checker_passed]
    kept = [i for i in ordered if i.checker_passed]
    rng.shuffle(failed)
    rng.shuffle(kept)
    want_failed = min(len(failed), max(quota - len(kept), (quota + 1) // 2))
    return failed[:want_failed] + kept[: quota - want_failed]


def draw(
    results: list[RunResult],
    quotas: dict[str, int],
    seed: int = AUDIT_SEED,
    *,
    keep_unreadable: bool = False,
) -> list[AuditItem]:
    """The audit sample: `quotas[lang]` items per language, from `results`. Each language's
    quota is spread over its (suite, model) cells, the remainder one each to cells chosen by
    `seed`; a cell with too few answers gives what it has. The items are shuffled, so their
    order says nothing of suite or model, and numbered `a001`, `a002`, ... in that order. The
    same runs, quotas and seed give the same sample. Unreadable items are then dropped
    (`readable`), leaving gaps in the numbering, so the sample is smaller than the quotas."""
    rng = random.Random(seed)
    cells: dict[tuple[str, str, str], list[AuditItem]] = defaultdict(list)
    for result in results:
        for item in candidates(result):
            cells[(item.lang, item.suite, item.model_id)].append(item)
    unknown = set(quotas) - {lang for lang, _, _ in cells}
    if unknown:
        raise ValueError(f"no scored answers in language(s) {sorted(unknown)}")
    sample: list[AuditItem] = []
    for lang in sorted(quotas):
        names = sorted(c for c in cells if c[0] == lang)
        base, extra = divmod(quotas[lang], len(names))
        bonus = set(rng.sample(names, extra))
        for name in names:
            sample += _take(cells[name], base + (name in bonus), rng)
    rng.shuffle(sample)
    numbered = [item.model_copy(update={"id": f"a{n:03d}"}) for n, item in enumerate(sample, 1)]
    return [item for item in numbered if keep_unreadable or readable(item)]


def readable(item: AuditItem) -> bool:
    """Whether a person can judge `item` by reading it (R200): not one of `UNREADABLE_ROWS`,
    and not failed by the word floor alone (failed with no violation listed), since counting
    hundreds of words is not reading."""
    floor_only = not item.checker_passed and not item.findings
    return item.row not in UNREADABLE_ROWS and not floor_only


class Agreement(BaseModel):
    """Agreement of one group of items: of the items the reader judged (not `unsure`), how
    many matched the bench, blind and final."""

    model_config = ConfigDict(frozen=True)

    items: int
    blind_judged: int
    blind_agree: int
    final_judged: int
    final_agree: int


class Disagreement(BaseModel):
    """An item whose final verdict differs from the bench's, with the reader's note."""

    model_config = ConfigDict(frozen=True)

    id: str
    suite: str
    model_id: str
    checker_passed: bool
    final: Verdict
    note: str


class AuditScore(BaseModel):
    """The audit's outcome: overall, by suite, by language and by the bench's verdict, and
    each remaining disagreement. `missing` lists items without a verdict."""

    model_config = ConfigDict(frozen=True)

    overall: Agreement
    by_suite: dict[str, Agreement]
    by_lang: dict[str, Agreement]
    by_checker: dict[str, Agreement]
    disagreements: list[Disagreement]
    missing: list[str]


def _agreement(pairs: list[tuple[AuditItem, ReaderVerdict]]) -> Agreement:
    def judged(field: str) -> list[bool]:
        out = []
        for item, verdict in pairs:
            said = getattr(verdict, field)
            if said != "unsure":
                out.append((said == "pass") == item.checker_passed)
        return out

    blind, final = judged("blind"), judged("final")
    return Agreement(
        items=len(pairs),
        blind_judged=len(blind),
        blind_agree=sum(blind),
        final_judged=len(final),
        final_agree=sum(final),
    )


def score(sample: list[AuditItem], verdicts: dict[str, ReaderVerdict]) -> AuditScore:
    """The reader's `verdicts` (by item id) against the bench's on `sample`. A verdict for an
    id the sample lacks raises `ValueError`."""
    stray = set(verdicts) - {item.id for item in sample}
    if stray:
        raise ValueError(f"verdicts for items not in the sample: {sorted(stray)}")
    pairs = [(item, verdicts[item.id]) for item in sample if item.id in verdicts]

    def grouped(by: str) -> dict[str, Agreement]:
        groups: dict[str, list[tuple[AuditItem, ReaderVerdict]]] = defaultdict(list)
        for item, verdict in pairs:
            name = getattr(item, by)
            groups[str(name) if by != "checker_passed" else ("pass" if name else "fail")].append(
                (item, verdict)
            )
        return {name: _agreement(groups[name]) for name in sorted(groups)}

    return AuditScore(
        overall=_agreement(pairs),
        by_suite=grouped("suite"),
        by_lang=grouped("lang"),
        by_checker=grouped("checker_passed"),
        disagreements=[
            Disagreement(
                id=item.id,
                suite=item.suite,
                model_id=item.model_id,
                checker_passed=item.checker_passed,
                final=verdict.final,
                note=verdict.note,
            )
            for item, verdict in pairs
            if verdict.final != ("pass" if item.checker_passed else "fail")
        ],
        missing=[item.id for item in sample if item.id not in verdicts],
    )
