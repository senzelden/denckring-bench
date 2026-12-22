"""What became of each answer (spec R216): the outcome rule, the breakdown that reproduces the
headline, the most broken rules, the outcome chart and published scores beside the headlines."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from denckring_bench import charts, external, outcomes

NS = "{http://www.w3.org/2000/svg}"


def _answer(model: str, lang: str, suite: str, outcome: str, **over: Any) -> dict[str, Any]:
    """An answers row whose fields give `outcome` under R216."""
    row: dict[str, Any] = {
        "model_id": model,
        "lang": lang,
        "reasoning": "high",
        "suite": suite,
        "is_control": False,
        "passed_strict": outcome == "pass",
        "passed": outcome in ("pass", "length_missed"),
        "refused": outcome == "refused",
        "error": "ModelCallError: boom" if outcome == "call_error" else None,
        "truncated": outcome == "truncated",
        "extraction_status": "empty" if outcome in ("no_answer", "truncated") else "fenced",
        "violation_rules": ["forbidden_letter"] if outcome == "rule_broken" else [],
    }
    row.update(over)
    return row


def _dataset(
    counts: dict[tuple[str, str], dict[str, dict[str, int]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Headlines and answers consistent with each other: per (model, lang), per suite, the
    number of answers of each outcome; the headline mean is the equal-weight mean of the suites'
    strict pass shares."""
    heads: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for (model, lang), suites in counts.items():
        passes = []
        for suite, per in suites.items():
            for outcome, n in per.items():
                rows += [_answer(model, lang, suite, outcome) for _ in range(n)]
            passes.append(per.get("pass", 0) / sum(per.values()))
        mean = sum(passes) / len(passes)
        heads.append(
            {
                "model_id": model,
                "lang": lang,
                "reasoning": "high",
                "headline_set": "5" if lang == "en" else "1",
                "protocol": "2",
                "mean": mean,
                "low": max(0.0, mean - 0.05),
                "high": min(1.0, mean + 0.05),
                "suites": [
                    {"suite": s, "strict_pass_at_1": p, "low": 0.0, "high": 1.0, "units": 1}
                    for s, p in zip(suites, passes, strict=True)
                ],
            }
        )
    return heads, rows


def _standard() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return _dataset(
        {
            ("alpha", "en"): {
                "lipograms": {"pass": 3, "rule_broken": 1},
                "chronogram": {"pass": 1, "truncated": 2, "no_answer": 1, "call_error": 2},
            },
            ("alpha", "de"): {
                "lipograms-de": {"pass": 1, "length_missed": 1},
                "chronogram-de": {"refused": 1, "rule_broken": 1, "pass": 2},
            },
            ("beta", "en"): {
                "lipograms": {"no_answer": 4},
                "chronogram": {"pass": 1, "rule_broken": 1},
            },
        }
    )


@pytest.mark.parametrize("outcome", outcomes.OUTCOME_NAMES)
def test_each_outcome_is_read_from_its_fields(outcome: str) -> None:
    assert outcomes.outcome_of(_answer("m", "en", "s", outcome)) == outcome


@pytest.mark.parametrize(
    ("over", "expected"),
    [
        # the cause before its symptom: a truncated answer is usually also empty
        ({"truncated": True, "extraction_status": "empty"}, "truncated"),
        ({"error": "x", "extraction_status": None}, "call_error"),
        ({"error": "x", "truncated": True}, "call_error"),
        ({"passed": True, "extraction_status": "empty"}, "no_answer"),
        ({"passed": True, "truncated": True}, "truncated"),
        ({"refused": True, "error": "x", "truncated": True}, "refused"),
        ({"extraction_status": "ambiguous"}, "no_answer"),
        ({"extraction_status": None}, "no_answer"),
        ({"extraction_status": "bare"}, "rule_broken"),
        ({"passed": True}, "length_missed"),
        # a strict pass wins over everything (a truncated answer that still passed)
        ({"passed_strict": True, "passed": True, "truncated": True}, "pass"),
    ],
)
def test_the_first_matching_outcome_wins(over: dict[str, Any], expected: str) -> None:
    row = _answer("m", "en", "s", "rule_broken", **over)
    assert outcomes.outcome_of(row) == expected


def test_the_pass_share_is_the_headline_and_a_row_adds_up_to_one() -> None:
    heads, rows = _standard()
    by = {(r["model_id"], r["lang"]): r for r in outcomes.breakdown(heads, rows)}
    for head in heads:
        row = by[(head["model_id"], head["lang"])]
        assert row["shares"]["pass"] == pytest.approx(head["mean"], abs=1e-12)
        assert sum(row["shares"].values()) == pytest.approx(1.0, abs=1e-12)
    # equal weight per suite, not per answer: lipograms 1/4 broken, chronogram 2/6 truncated
    alpha = by[("alpha", "en")]["shares"]
    assert alpha["rule_broken"] == pytest.approx(0.25 / 2)
    assert alpha["truncated"] == pytest.approx((2 / 6) / 2)
    assert alpha["pass"] == pytest.approx((3 / 4 + 1 / 6) / 2)


def test_pass_of_graded_is_the_mean_pass_share_among_graded_answers() -> None:
    heads, rows = _standard()
    by = {(r["model_id"], r["lang"]): r for r in outcomes.breakdown(heads, rows)}
    # alpha en: lipograms 3 of 4 graded, chronogram 1 of 1 graded
    assert by[("alpha", "en")]["answered_pass"] == pytest.approx((3 / 4 + 1) / 2)
    # alpha de: lipograms 1 of 2 (a length miss is graded), chronogram 2 of 3 (refusal is not)
    assert by[("alpha", "de")]["answered_pass"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    # beta en: no lipogram answer was graded, so there is no such rate
    assert by[("beta", "en")]["answered_pass"] is None


def test_a_breakdown_that_does_not_reproduce_the_headline_is_refused() -> None:
    heads, rows = _standard()
    heads[0] = {**heads[0], "mean": heads[0]["mean"] + 0.01}
    with pytest.raises(ValueError, match="is not the headline"):
        outcomes.breakdown(heads, rows)


def test_a_headline_suite_without_answers_is_refused() -> None:
    heads, rows = _standard()
    rows = [r for r in rows if not (r["model_id"] == "beta" and r["suite"] == "lipograms")]
    with pytest.raises(ValueError, match="no answers for beta en lipograms"):
        outcomes.breakdown(heads, rows)


def test_controls_and_other_levels_are_not_counted() -> None:
    heads, rows = _standard()
    extra = [
        _answer("alpha", "en", "lipograms", "rule_broken", is_control=True),
        _answer("alpha", "en", "lipograms", "rule_broken", reasoning="low"),
    ]
    assert outcomes.breakdown(heads, rows + extra) == outcomes.breakdown(heads, rows)


def test_the_table_follows_the_order_given_and_shows_three_decimals() -> None:
    heads, rows = _standard()
    shares = outcomes.breakdown(heads, rows)
    text = outcomes.table("en", shares, ["beta", "alpha", "missing"])
    lines = text.splitlines()
    assert lines[0].startswith("| Model | Reasoning | Pass | Rule broken |")
    assert lines[0].endswith("| Refused | Pass of graded |")
    assert [line.split(" | ")[0] for line in lines[2:]] == ["| beta", "| alpha"]
    assert lines[2].endswith("| - |") and "0.250" in lines[2]


def test_broken_rules_count_each_rule_once_per_answer_with_ties_by_name() -> None:
    heads, rows = _dataset({("m", "en"): {"s": {"pass": 1}, "t": {"pass": 1}}})
    rows += [
        _answer("m", "en", "s", "rule_broken", violation_rules=["b", "a", "b"]),
        _answer("m", "en", "s", "rule_broken", violation_rules=["c"]),
        _answer("m", "en", "t", "rule_broken", violation_rules=["a"]),
        _answer("m", "en", "other-suite", "rule_broken", violation_rules=["z"]),
        _answer("m", "en", "s", "truncated", violation_rules=["z"]),
        _answer("m", "en", "s", "rule_broken", violation_rules=["z"], is_control=True),
        _answer("m", "en", "s", "rule_broken", violation_rules=["z"], reasoning="low"),
    ]
    (row,) = outcomes.broken_rules(heads, rows, top=2)
    assert row["broken"] == 3
    assert row["rules"] == [("a", 2 / 3), ("b", 1 / 3)]
    text = outcomes.rules_table("en", [row], ["m"])
    assert "| m | 3 | `a` 0.67, `b` 0.33 |" in text


# --- the outcome chart -------------------------------------------------------------------------


def _bars(svg: str) -> dict[tuple[str, str], list[ET.Element]]:
    root = ET.fromstring(svg)
    bars: dict[tuple[str, str], list[ET.Element]] = {}
    for e in root.iter(NS + "rect"):
        if "seg" in (e.get("class") or "").split():
            bars.setdefault((e.get("data-model", ""), e.get("data-lang", "")), []).append(e)
    return bars


def test_each_bar_is_the_outcome_shares_in_order_and_starts_at_the_panel() -> None:
    heads, rows = _standard()
    svg = charts.outcome_chart(heads, rows)
    bars = _bars(svg)
    shares = {(r["model_id"], r["lang"]): r["shares"] for r in outcomes.breakdown(heads, rows)}
    assert set(bars) == set(shares)
    starts = {}
    for key, segs in bars.items():
        names = [s.get("data-outcome") for s in segs]
        assert names == [n for n in outcomes.OUTCOME_NAMES if shares[key][n] > 0]
        for seg in segs:
            name = seg.get("data-outcome", "")
            assert float(seg.get("data-value", "")) == shares[key][name]
            width = float(seg.get("width", "")) + charts.SEG_GAP
            assert width == pytest.approx(shares[key][name] * charts.BAR_W, abs=0.1)
            assert name in (seg.get("class") or "")
        starts[key] = float(segs[0].get("x", ""))
    # one panel per language, English first; every English bar starts at the same x
    assert starts[("alpha", "en")] == starts[("beta", "en")] < starts[("alpha", "de")]


def test_the_chart_colours_are_literal_with_a_dark_override_and_the_order_is_r215s() -> None:
    heads, rows = _standard()
    svg = charts.outcome_chart(heads, rows)
    style = svg.split("<style>")[1].split("</style>")[0]
    assert "var(" not in style and "--" not in style
    light, dark = style.split("@media (prefers-color-scheme: dark)")
    for name, lt, dk in charts.OUTCOME_ROLES:
        assert f".seg.{name},.swatch.{name}{{fill:{lt}}}" in light
        assert f".seg.{name},.swatch.{name}{{fill:{dk}}}" in dark
    assert [r[0] for r in charts.OUTCOME_ROLES] == list(outcomes.OUTCOME_NAMES)
    labels = [
        e.text
        for e in ET.fromstring(svg).iter(NS + "text")
        if e.get("text-anchor") == "end" and e.get("class") == "t"
    ]
    assert labels == charts.model_order(heads)
    for theme in ("light", "dark"):
        fixed = charts.outcome_chart(heads, rows, theme)
        assert "@media" not in fixed


def test_the_chart_footnote_counts_the_suites_of_the_rows() -> None:
    heads, rows = _standard()
    assert "mean over the two headline suites" in charts.outcome_chart(heads, rows)


def test_the_chart_is_deterministic_xml_with_one_decimal_coordinates() -> None:
    heads, rows = _standard()
    svg = charts.outcome_chart(heads, rows)
    assert svg == charts.outcome_chart(heads, rows)
    root = ET.fromstring(svg)
    assert root.find(NS + "title") is not None and root.find(NS + "desc") is not None
    for attr in re.findall(r'\b(?:x|y|width|height)="([^"]*)"', svg):
        assert re.fullmatch(r"-?\d+(\.\d)?", attr), attr


def test_draw_all_adds_the_outcome_chart_in_three_themes() -> None:
    heads, rows = _standard()
    names = set(charts.draw_all(heads, rows))
    assert len(names) == 12
    assert {"outcomes.svg", "outcomes-light.svg", "outcomes-dark.svg"} <= names


# --- published scores --------------------------------------------------------------------------


_TOML = """
[source]
name = "Index"
version = "v1"
accessed = "2026-12-22"
note = "A note."

[[model]]
model_id = "alpha"
url = "https://example.org/alpha"
index = 38
index_variant = "High"
index_same_level = true
ifbench = 65.1

[[model]]
model_id = "beta"
url = "https://example.org/beta"
"""


def test_published_scores_sit_beside_the_headlines_and_mark_another_level(tmp_path: Path) -> None:
    path = tmp_path / "scores.toml"
    path.write_text(_TOML, encoding="utf-8")
    heads, _ = _standard()
    text = external.table(external.load(path), heads, ["alpha", "beta", "gamma"])
    lines = text.splitlines()
    assert lines[0] == "| Model | English | German | Index v1 | IFBench |"
    en, de = heads[0]["mean"], heads[1]["mean"]
    assert lines[2] == f"| alpha | {en:.3f} | {de:.3f} | 38 (High) | 65.1* |"
    assert lines[3].startswith("| beta |") and lines[3].endswith("| - | - | - |")
    assert lines[4] == "| gamma | - | - | - | - |"
    assert "read 2026-12-22" in text and "A note." in text


@pytest.mark.parametrize(
    "text",
    [
        _TOML + '\n[[model]]\nmodel_id = "alpha"\nurl = "u"\n',
        _TOML.replace('note = "A note."', 'note = "A note."\nextra = 1'),
        _TOML.replace("index = 38", 'index = "high"'),
        # a level match must name the level it matches, and have a score
        _TOML.replace('index_variant = "High"\n', ""),
        _TOML + "ifbench_same_level = true\n",
    ],
)
def test_a_malformed_scores_file_is_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "scores.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        external.load(path)


def test_the_committed_scores_file_loads_and_names_only_published_models() -> None:
    path = Path(__file__).parents[1] / "docs" / "report" / "artificial-analysis-2026-12-22.toml"
    scores = external.load(path)
    assert scores.source.accessed == "2026-12-22" and scores.source.version == "v5.1"
    for model in scores.model:
        assert model.url.startswith("https://artificialanalysis.ai/models/"), model.model_id
        # a level match needs the level named
        if model.index_same_level:
            assert model.index_variant
        if model.ifbench_same_level:
            assert model.ifbench_variant
