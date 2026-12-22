"""What became of each answer (spec D21, R216): every answer of a headline suite gets exactly one
outcome, and a model's outcome shares are averaged over the suites with the headline's equal
weights, so the `pass` share is the headline itself and the shares of one row add up to 1.

The outcome is read from the published answer row alone (`export._answer`), first match wins:
a strict pass, a refusal, a failed call, an answer cut off at the token budget, no usable answer,
a checker pass that misses a stated length, and otherwise a broken rule. The order puts the cause
before its symptom: a truncated answer is usually also empty, and counts as truncated.
"""

from collections.abc import Mapping
from typing import Any

Rows = list[dict[str, Any]]

#: The outcomes in table and stack order, with their column labels.
OUTCOMES: tuple[tuple[str, str], ...] = (
    ("pass", "Pass"),
    ("rule_broken", "Rule broken"),
    ("length_missed", "Length missed"),
    ("no_answer", "No usable answer"),
    ("truncated", "Truncated"),
    ("call_error", "Call failed"),
    ("refused", "Refused"),
)
OUTCOME_NAMES = tuple(name for name, _ in OUTCOMES)
#: Extraction statuses that leave nothing to grade: no text, or several candidate answers.
UNUSABLE = frozenset({"empty", "ambiguous", None})
#: How far a computed `pass` share may sit from the published headline before it is an error.
TOLERANCE = 1e-9


def outcome_of(row: Mapping[str, Any]) -> str:
    """The one outcome of an answers row (R216)."""
    if row["passed_strict"]:
        return "pass"
    if row["refused"]:
        return "refused"
    if row["error"] is not None:
        return "call_error"
    if row["truncated"]:
        return "truncated"
    if row["extraction_status"] in UNUSABLE:
        return "no_answer"
    if row["passed"]:
        return "length_missed"
    return "rule_broken"


def _subject(row: Mapping[str, Any]) -> tuple[str, str, str | None]:
    return row["model_id"], row["lang"], row["reasoning"]


def breakdown(headlines: Rows, answers: Rows) -> Rows:
    """One row per headline row: the model, language and level, the outcome shares (`shares`,
    each the equal-weight mean over the headline's suites) and `answered_pass`, the mean over the
    suites of the pass share among graded answers (pass, rule broken, length missed; None if a
    suite has none). Raises `ValueError` when a suite has no answers or the `pass` share does
    not reproduce the headline, so a table can never disagree with the headline it explains."""
    grouped: dict[tuple[tuple[str, str, str | None], str], list[str]] = {}
    for row in answers:
        if row["is_control"]:
            continue
        grouped.setdefault((_subject(row), row["suite"]), []).append(outcome_of(row))
    out: Rows = []
    for head in headlines:
        subject = _subject(head)
        suites = [s["suite"] for s in head["suites"]]
        shares = dict.fromkeys(OUTCOME_NAMES, 0.0)
        answered: list[float] = []
        for suite in suites:
            seen = grouped.get((subject, suite))
            if not seen:
                raise ValueError(f"no answers for {subject[0]} {subject[1]} {suite}")
            for name in OUTCOME_NAMES:
                shares[name] += seen.count(name) / len(seen) / len(suites)
            graded = sum(seen.count(n) for n in ("pass", "rule_broken", "length_missed"))
            if graded:
                answered.append(seen.count("pass") / graded)
        if abs(shares["pass"] - head["mean"]) > TOLERANCE:
            raise ValueError(
                f"{subject[0]} {subject[1]}: pass share {shares['pass']!r} is not the headline "
                f"{head['mean']!r}"
            )
        out.append(
            {
                "model_id": subject[0],
                "lang": subject[1],
                "reasoning": subject[2],
                "headline_set": head["headline_set"],
                "shares": shares,
                "answered_pass": (
                    sum(answered) / len(answered) if len(answered) == len(suites) else None
                ),
            }
        )
    return out


def _share(value: float) -> str:
    return f"{value:.3f}"


def table(lang: str, rows: Rows, order: list[str]) -> str:
    """One language's outcome table in Markdown, models in `order` (the charts' order, R215)."""
    mine = {row["model_id"]: row for row in rows if row["lang"] == lang}
    head = ["Model", "Reasoning", *(label for _, label in OUTCOMES), "Pass of graded"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for model in order:
        row = mine.get(model)
        if row is None:
            continue
        answered = row["answered_pass"]
        cells = [
            model,
            row["reasoning"] or "-",
            *(_share(row["shares"][name]) for name in OUTCOME_NAMES),
            "-" if answered is None else _share(answered),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def broken_rules(headlines: Rows, answers: Rows, top: int = 3) -> Rows:
    """Per headline row, the `top` rules most often broken among its rule-broken answers: each
    rule with the share of those answers that break it (an answer may break several, so shares
    need not add up to 1); ties by rule name."""
    subjects = {_subject(h): {s["suite"] for s in h["suites"]} for h in headlines}
    seen: dict[tuple[str, str, str | None], list[list[str]]] = {}
    for row in answers:
        subject = _subject(row)
        if row["is_control"] or row["suite"] not in subjects.get(subject, ()):
            continue
        if outcome_of(row) == "rule_broken":
            seen.setdefault(subject, []).append(sorted(set(row["violation_rules"])))
    out: Rows = []
    for head in headlines:
        subject = _subject(head)
        broken = seen.get(subject, [])
        counts: dict[str, int] = {}
        for rules in broken:
            for rule in rules:
                counts[rule] = counts.get(rule, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
        out.append(
            {
                "model_id": subject[0],
                "lang": subject[1],
                "broken": len(broken),
                "rules": [(rule, n / len(broken)) for rule, n in ranked],
            }
        )
    return out


def rules_table(lang: str, rows: Rows, order: list[str]) -> str:
    """One language's most broken rules in Markdown, models in `order`."""
    mine = {row["model_id"]: row for row in rows if row["lang"] == lang}
    lines = ["| Model | Rule-broken answers | Most broken rules (share of them) |", "|---|---|---|"]
    for model in order:
        row = mine.get(model)
        if row is None:
            continue
        rules = ", ".join(f"`{rule}` {share:.2f}" for rule, share in row["rules"]) or "-"
        lines.append(f"| {model} | {row['broken']} | {rules} |")
    return "\n".join(lines) + "\n"
