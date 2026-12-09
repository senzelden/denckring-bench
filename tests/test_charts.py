"""The three charts (spec D21, R212): drawn from hand-made rows, read back as XML."""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from denckring_bench import charts

NS = "{http://www.w3.org/2000/svg}"
SUITES = ("constraints-hard", "lipograms", "lipograms-length", "chronogram", "vigilance")


def _row(model: str, lang: str, mean: float, per_suite: float | None = None) -> dict[str, Any]:
    suffix = "" if lang == "en" else f"-{lang}"
    value = mean if per_suite is None else per_suite
    return {
        "model_id": model,
        "reasoning": "high",
        "lang": lang,
        "headline_set": "5" if lang == "en" else "1",
        "protocol": "2",
        "mean": mean,
        "low": max(0.0, mean - 0.05),
        "high": min(1.0, mean + 0.05),
        "suites": [
            {
                "suite": s + suffix,
                "fingerprint": "f",
                "units": 30,
                "strict_pass_at_1": min(1.0, max(0.0, value + 0.01 * i)),
                "low": 0.0,
                "high": 1.0,
                "seeds": [1],
            }
            for i, s in enumerate(SUITES)
        ],
    }


def _heads() -> list[dict[str, Any]]:
    return [
        _row("zeta", "en", 0.5),
        _row("alpha", "en", 0.9),
        _row("beta", "en", 0.5),  # ties with zeta: by model id
        _row("german-only", "de", 0.95),  # no English headline: after the English ones
        _row("alpha", "de", 0.7),
        _row("omega", "de", 0.2),
        _row("omega", "en", 0.1),
    ]


def _answer(
    model: str, lang: str, words: int, strict: bool, control: bool = False
) -> dict[str, Any]:
    suite = "lipograms-length" if lang == "en" else "lipograms-length-de"
    return {
        "model_id": model,
        "lang": lang,
        "suite": suite,
        "is_control": control,
        "passed_strict": strict,
        "instance": json.dumps({"words": words, "forbidden": "ab"}),
    }


def _answers() -> list[dict[str, Any]]:
    rows = [
        _answer("alpha", "en", 75, True),
        _answer("alpha", "en", 75, False),
        _answer("alpha", "en", 75, True),
        _answer("alpha", "en", 75, False, control=True),  # would make 2/4, not 2/3
        _answer("alpha", "en", 150, False),
        _answer("alpha", "de", 75, True),
        _answer("alpha", "de", 150, True),
        _answer("beta", "en", 300, True),
        _answer("beta", "en", 600, False),
    ]
    rows.append({**_answer("alpha", "en", 75, True), "suite": "vigilance"})  # other suite
    return rows


def _root(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def _marks(root: ET.Element, tag: str = "circle") -> list[ET.Element]:
    return [e for e in root.iter(NS + tag) if "data-value" in e.attrib]


def test_every_chart_is_xml_with_title_and_desc_and_deterministic() -> None:
    first = charts.draw(_heads(), _answers())
    assert set(first) == {"headline.svg", "suites.svg", "lipogram-length.svg"}
    assert first == charts.draw(_heads(), _answers())
    for name, svg in first.items():
        root = _root(svg)
        assert root.get("role") == "img" and root.get("aria-labelledby") == "title desc", name
        assert root.find(NS + "title") is not None and root.find(NS + "desc") is not None
        # transparent: no surface rect (only the heatmap's cells draw rects)
        rects = list(root.iter(NS + "rect"))
        assert len(rects) == (len(_heads()) * len(SUITES) if name == "suites.svg" else 0), name


def test_coordinates_have_at_most_one_decimal() -> None:
    for svg in charts.draw(_heads(), _answers()).values():
        for attr in re.findall(r'\b(?:x|y|cx|cy|x1|x2|y1|y2|width|height)="([^"]*)"', svg):
            assert re.fullmatch(r"-?\d+(\.\d)?", attr), attr


def test_dark_mode_overrides_every_role() -> None:
    svg = charts.draw(_heads(), _answers())["headline.svg"]
    style = _root(svg).find(NS + "style")
    assert style is not None and style.text is not None
    light, dark = style.text.split("@media (prefers-color-scheme: dark)")
    for name, light_value, dark_value in charts.ROLES:
        assert f"--{name}:{light_value}" in light
        assert f"--{name}:{dark_value}" in dark
    assert [r[1:] for r in charts.ROLES][:2] == [("#191919", "#efefef"), ("#666666", "#9c9c9c")]


def test_the_model_order() -> None:
    # English mean descending (ties by id), then German-only models by German mean
    assert charts.model_order(_heads()) == ["alpha", "beta", "zeta", "omega", "german-only"]


def test_headline_dots_sit_at_the_axis_mapping_of_the_mean() -> None:
    heads = _heads()
    root = _root(charts.headline_chart(heads))
    dots = {(d.get("data-model"), d.get("data-lang")): d for d in _marks(root)}
    assert len(dots) == len(heads)
    for row in heads:
        dot = dots[(row["model_id"], row["lang"])]
        assert dot.get("data-value") == repr(row["mean"])
        expected = charts.HEAD_LEFT + row["mean"] * charts.HEAD_WIDTH
        assert float(dot.get("cx", "")) == pytest.approx(expected, abs=0.06)
    # rows in the stated order, English above German within a row
    order = charts.model_order(heads)
    for lang in ("en", "de"):
        ys = [float(dots[(m, lang)].get("cy", "")) for m in order if (m, lang) in dots]
        assert ys == sorted(ys)
    assert float(dots[("alpha", "en")].get("cy", "")) < float(dots[("alpha", "de")].get("cy", ""))
    title = dots[("alpha", "en")].find(NS + "title")
    assert title is not None and title.text == "alpha, English: 0.900 (0.850-0.950)"


def test_headline_legend_only_with_both_languages() -> None:
    both = charts.headline_chart(_heads())
    assert "English (headline set 5)" in both and "German (headline set 1)" in both
    english = charts.headline_chart([r for r in _heads() if r["lang"] == "en"])
    assert "headline set" not in english
    assert "headline set" not in english


def test_heatmap_has_one_cell_per_model_suite_language_with_the_text_rule() -> None:
    heads = _heads()
    root = _root(charts.suite_heatmap(heads))
    cells = [g for g in root.iter(NS + "g") if g.get("class") == "cell"]
    assert len(cells) == len(heads) * len(SUITES)
    seen = set()
    for g in cells:
        key = (g.get("data-model"), g.get("data-suite"), g.get("data-lang"))
        seen.add(key)
        row = next(r for r in heads if (r["model_id"], r["lang"]) == (key[0], key[2]))
        suite = next(s for s in row["suites"] if s["suite"].removesuffix("-de") == key[1])
        value = suite["strict_pass_at_1"]
        assert g.get("data-value") == repr(value)
        rect, text = g.find(NS + "rect"), g.find(NS + "text")
        assert rect is not None and text is not None and text.text == f"{value:.2f}"
        step = charts.RAMP.index(rect.get("fill", ""))
        assert step == round(value * 12)
        assert text.get("fill") == ("#191919" if step < charts.RAMP.index("#338ced") else "#ffffff")
        title = g.find(NS + "title")
        assert title is not None and title.text is not None
        assert key[0] is not None and key[1] is not None
        assert key[0] in title.text and key[1] in title.text and "30 units" in title.text
    assert len(seen) == len(cells)


def test_heatmap_extreme_cells_use_the_ends_of_the_ramp() -> None:
    low = charts._fill(0.0)
    high = charts._fill(1.0)
    assert low == ("#cce3fd", "#191919") and high == ("#0e3d7e", "#ffffff")
    assert charts._fill(0.5)[1] == "#ffffff"  # step 6 is #338ced: white text from there


def test_heatmap_panels_are_titled_per_language_english_first() -> None:
    svg = charts.suite_heatmap(_heads())
    assert svg.index("English, headline set 5") < svg.index("German, headline set 1")


def test_ladder_rate_is_the_strict_share_without_controls() -> None:
    root = _root(charts.length_ladder(_answers(), charts.model_order(_heads())))
    dots = {(d.get("data-model"), d.get("data-lang"), d.get("data-words")): d for d in _marks(root)}
    assert float(dots[("alpha", "en", "75")].get("data-value", "")) == pytest.approx(2 / 3)
    assert dots[("alpha", "en", "150")].get("data-value") == "0.0"
    assert dots[("alpha", "de", "150")].get("data-value") == "1.0"
    assert dots[("beta", "en", "300")].get("data-value") == "1.0"
    assert ("alpha", "en", "300") not in dots
    assert ("zeta", "en", "75") not in dots  # no rows: the panel omits the line
    assert len(dots) == 6


def test_ladder_has_a_panel_per_model_four_to_a_row() -> None:
    order = [f"m{i}" for i in range(9)]
    root = _root(charts.length_ladder(_answers(), order))
    panels = [g for g in root.findall(NS + "g")]
    assert len(panels) == 9
    xs = [re.findall(r"translate\(([\d.]+) ([\d.]+)\)", p.get("transform", ""))[0] for p in panels]
    assert len({x for x, _ in xs}) == 4 and len({y for _, y in xs}) == 3


def test_read_returns_the_tables_of_a_directory(tmp_path: Path) -> None:
    (tmp_path / "headlines.jsonl").write_text(json.dumps(_heads()[0]) + "\n", encoding="utf-8")
    (tmp_path / "answers.jsonl").write_text(json.dumps(_answers()[0]) + "\n", encoding="utf-8")
    heads, answers = charts.read(tmp_path)
    assert heads == [_heads()[0]] and answers == [_answers()[0]]
