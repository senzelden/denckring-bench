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


def _marks(root: ET.Element) -> list[ET.Element]:
    """The data marks: English circles and German diamonds (R215)."""
    return [
        e
        for e in root.iter()
        if e.tag in (NS + "circle", NS + "polygon") and "data-value" in e.attrib
    ]


def _centre(mark: ET.Element) -> tuple[float, float]:
    if mark.tag == NS + "circle":
        return float(mark.get("cx", "")), float(mark.get("cy", ""))
    points = [tuple(map(float, p.split(","))) for p in mark.get("points", "").split()]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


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
        assert light_value in light, name
        assert dark_value in dark, name


def test_no_colour_depends_on_css_custom_properties() -> None:  # R215
    # A viewer without CSS variables (Inkscape, some image tools) drew every mark black.
    for theme in charts.THEMES:
        for name, svg in charts.draw(_heads(), _answers(), theme=theme).items():
            assert "var(" not in svg and "--" not in svg.split("<style>")[1].split("</style>")[0], (
                theme,
                name,
            )


def test_german_marks_are_diamonds_and_english_marks_circles() -> None:  # R215
    for svg in charts.draw(_heads(), _answers()).values():
        root = _root(svg)
        for mark in _marks(root):
            lang = mark.get("data-lang")
            assert mark.tag == NS + ("circle" if lang == "en" else "polygon"), (lang, mark.tag)
    root = _root(charts.headline_chart(_heads()))
    keys = {e.get("class"): e.tag for e in root.iter() if "key" in (e.get("class") or "")}
    assert keys == {"key en": NS + "circle", "key de": NS + "polygon"}
    assert [r[1:] for r in charts.ROLES][:2] == [("#191919", "#efefef"), ("#666666", "#9c9c9c")]


def test_the_model_order() -> None:
    # R215: the mean of the languages a model has, descending; ties by id
    assert charts.model_order(_heads()) == ["german-only", "alpha", "beta", "zeta", "omega"]


def test_headline_dots_sit_at_the_axis_mapping_of_the_mean() -> None:
    heads = _heads()
    root = _root(charts.headline_chart(heads))
    order = charts.model_order(heads)
    dots = {(d.get("data-model"), d.get("data-lang")): d for d in _marks(root)}
    assert len(dots) == len(heads)
    for row in heads:
        dot = dots[(row["model_id"], row["lang"])]
        assert dot.get("data-value") == repr(row["mean"])
        expected = charts.label_left(order) + row["mean"] * charts.HEAD_WIDTH
        assert _centre(dot)[0] == pytest.approx(expected, abs=0.06)
    # rows in the stated order, English above German within a row
    for lang in ("en", "de"):
        ys = [_centre(dots[(m, lang)])[1] for m in order if (m, lang) in dots]
        assert ys == sorted(ys)
    assert _centre(dots[("alpha", "en")])[1] < _centre(dots[("alpha", "de")])[1]
    title = dots[("alpha", "en")].find(NS + "title")
    assert title is not None and title.text == "alpha, English: 0.900 (0.850-0.950)"


def test_headline_legend_only_with_both_languages() -> None:
    both = charts.headline_chart(_heads())
    assert "English (headline set 5)" in both and "German (headline set 1)" in both
    english = charts.headline_chart([r for r in _heads() if r["lang"] == "en"])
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


LONG = "qwen3:30b-a3b-instruct-2507-q4_K_M"


def _text_extents(svg: str) -> list[tuple[float, str]]:
    """(x, anchor) of every text with its own x; ladder panels are shifted by their group."""
    root = _root(svg)
    return [
        (float(t.get("x", "0")), t.get("text-anchor", "start"))
        for t in root.iter(NS + "text")
        if t.get("x") is not None
    ]


def test_a_34_character_id_never_clips_and_the_width_covers_it() -> None:
    assert len(LONG) == 34
    heads = [_row(LONG, "en", 0.9), _row(LONG, "de", 0.8), _row("short", "en", 0.5)]
    for svg in (charts.headline_chart(heads), charts.suite_heatmap(heads)):
        root = _root(svg)
        assert min(x for x, _ in _text_extents(svg)) >= 0
        label = next(t for t in root.iter(NS + "text") if t.text == LONG)
        assert float(label.get("x", "0")) - charts.CHAR_W * len(LONG) >= 0
        assert float(root.get("width", "0")) >= charts.label_left([LONG]) + 5 * 66
    ladder = charts.length_ladder(_answers(), [LONG, "alpha"])
    root = _root(ladder)
    panels = root.findall(NS + "g")
    xs = [float(re.findall(r"translate\(([\d.]+) ", p.get("transform", ""))[0]) for p in panels]
    assert xs[1] - xs[0] >= charts.PLOT_X + charts.CHAR_W * len(LONG)
    assert float(root.get("width", "0")) >= xs[-1] + charts.PLOT_X + charts.CHAR_W * 5
    assert min(xs) >= 0


def test_the_default_width_is_the_minimum() -> None:
    root = _root(charts.headline_chart(_heads()))
    assert root.get("width") == "760" and charts.label_left(["a"]) == charts.HEAD_LEFT


def test_a_repeated_model_and_language_in_the_headlines_is_refused() -> None:
    heads = [*_heads(), _row("alpha", "en", 0.3)]
    with pytest.raises(ValueError, match="alpha.*en"):
        charts.draw(heads, _answers())


def test_one_model_and_language_at_two_reasoning_levels_is_refused() -> None:
    rows = [{**r, "reasoning": "high"} for r in _answers()]
    rows[0] = {**rows[0], "reasoning": "low"}
    with pytest.raises(ValueError, match="alpha.*en.*reasoning"):
        charts.draw(_heads(), rows)


def test_fixed_themes_have_no_media_query_and_their_own_inks() -> None:
    for theme, ink in (("light", "#191919"), ("dark", "#efefef")):
        drawn = charts.draw(_heads(), _answers(), theme=theme)  # type: ignore[arg-type]
        assert set(drawn) == {"headline.svg", "suites.svg", "lipogram-length.svg"}
        for svg in drawn.values():
            assert "@media" not in svg and f".t{{fill:{ink}}}" in svg
            other = "#efefef" if theme == "light" else "#191919"
            assert f".t{{fill:{other}}}" not in svg
    assert charts.draw(_heads(), _answers()) == charts.draw(_heads(), _answers(), theme="auto")
    assert "@media (prefers-color-scheme: dark)" in charts.draw(_heads(), _answers())["suites.svg"]


def test_the_three_charts_have_three_theme_files_each() -> None:
    # draw_all adds the outcome chart (tests/test_outcomes.py), which needs every suite's answers
    names = {
        charts.variant_name(name, theme)
        for theme in charts.THEMES
        for name in charts.draw(_heads(), _answers(), theme)
    }
    assert len(names) == 9 and "headline-dark.svg" in names and "lipogram-length-light.svg" in names


def test_the_ladder_legend_names_the_sets_it_is_given() -> None:
    order = charts.model_order(_heads())
    svg = charts.length_ladder(_answers(), order, {"en": "5", "de": "1"})
    assert "English (headline set 5)" in svg and "German (headline set 1)" in svg
    assert "headline set" not in charts.length_ladder(_answers(), order)


def test_coordinates_never_print_negative_zero() -> None:
    assert charts._n(-0.04) == "0" and charts._n(-0.0) == "0" and charts._n(2.0) == "2"


def test_data_values_are_float_reprs() -> None:
    heads = [_row("a", "en", 1), _row("a", "de", 0)]  # ints in a hand-made row
    svg = charts.headline_chart(heads)
    assert 'data-value="1.0"' in svg and 'data-value="0.0"' in svg


def test_the_german_ladder_line_sits_below_the_english_when_values_are_equal() -> None:
    rows = [_answer("alpha", "en", 75, True), _answer("alpha", "de", 75, True)]
    root = _root(charts.length_ladder(rows, ["alpha"]))
    dots = {d.get("data-lang"): d for d in _marks(root)}
    assert _centre(dots["de"])[1] - _centre(dots["en"])[1] == pytest.approx(1.5, abs=0.06)
    assert dots["de"].get("data-value") == dots["en"].get("data-value") == "1.0"
    desc = root.find(NS + "desc")
    assert desc is not None and desc.text is not None and "lower" in desc.text


def test_ladder_rows_leave_room_for_tick_labels() -> None:
    # a panel's x tick labels end at oy+26+PLOT_H+14+6; the next row's title sits at its oy+8
    assert charts.SLOT_H - 8 > 26 + charts.PLOT_H + 14 + 6 + 13


def test_the_headline_title_names_the_rows_protocols() -> None:
    def title(rows: list[dict[str, Any]]) -> str:
        texts = [
            t.text or ""
            for t in _root(charts.headline_chart(rows)).iter()
            if "title" in t.attrib.get("class", "")
        ]
        return texts[0]

    assert title(_heads()) == "denckring-bench, protocol 2"
    three = [{**row, "protocol": "3"} for row in _heads()]
    assert title(three) == "denckring-bench, protocol 3"
    mixed = [{**row, "protocol": "3"} if i == 0 else row for i, row in enumerate(_heads())]
    assert title(mixed) == "denckring-bench, protocols 2 and 3"


def test_fixed_themes_sit_on_an_opaque_rounded_surface_and_auto_does_not() -> None:
    for theme, colour in (("light", "#ffffff"), ("dark", "#191919")):
        for svg in charts.draw(_heads(), _answers(), theme=theme).values():  # type: ignore[arg-type]
            root = _root(svg)
            first = [e for e in root if e.tag.endswith("rect")][0]
            assert first.attrib["fill"] == colour and first.attrib["rx"] == "8"
            assert first.attrib["width"] == root.attrib["width"]
            assert first.attrib["height"] == root.attrib["height"]
            assert list(root).index(first) < list(root).index(
                [e for e in root if e.tag.endswith("text")][0]
            )
    for svg in charts.draw(_heads(), _answers()).values():
        assert not [e for e in _root(svg) if e.tag.endswith("rect")]
