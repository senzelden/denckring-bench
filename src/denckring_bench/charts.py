"""The charts of the published results (spec D21, R212; the outcome chart R216), drawn as
hand-written SVG from the dataset's own rows (`export.Dataset.headlines` and `.answers`, or the same
rows read back from an exported directory), so a figure cannot disagree with the table it shows. No
plotting library; the output is deterministic (same rows, same bytes), has a transparent background,
and writes its colours as literal values (no CSS custom properties, which some viewers ignore, R215)
with a dark-mode override. German marks are diamonds and English marks circles, so the languages
differ without colour."""

import json
import math
from pathlib import Path
from typing import Any, Literal
from xml.sax.saxutils import escape, quoteattr

from denckring_bench import outcomes

Rows = list[dict[str, Any]]
Theme = Literal["auto", "light", "dark"]
THEMES: tuple[Theme, ...] = ("auto", "light", "dark")

HEADLINE_FILE = "headline.svg"
SUITES_FILE = "suites.svg"
LADDER_FILE = "lipogram-length.svg"

LANGUAGES = ("en", "de")
LANGUAGE_NAMES = {"en": "English", "de": "German"}
#: The suites of both headline sets, in the heatmap's column order.
SUITE_COLUMNS = ("constraints-hard", "lipograms", "lipograms-length", "chronogram", "vigilance")
LENGTH_SUITES = {"en": "lipograms-length", "de": "lipograms-length-de"}

#: The colour roles: name, light, dark.
ROLES = (
    ("ink", "#191919", "#efefef"),
    ("ink2", "#666666", "#9c9c9c"),
    ("grid", "#e7e7e7", "#303030"),
    ("axis", "#c2c2c2", "#474747"),
    ("ring", "#ffffff", "#191919"),
    ("en", "#257de0", "#338ced"),
    ("de", "#f47230", "#e76624"),
)

#: The sequential blue ramp of the heatmap, light to dark, the same in both modes.
RAMP = (
    "#cce3fd",
    "#b6d5f8",
    "#9dc8f7",
    "#84b9f3",
    "#6aabf1",
    "#519ced",
    "#338ced",
    "#257de0",
    "#2370cd",
    "#1b64be",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
)
#: Cell text: dark on the steps lighter than `#338ced` (index 6), white otherwise.
DARK_TEXT, LIGHT_TEXT = "#191919", "#ffffff"
FIRST_DARK_STEP = RAMP.index("#338ced")

WIDTH = 760
#: The headline chart's plot area: x of the 0 tick, its width, y of the first row, row height.
HEAD_LEFT, HEAD_WIDTH, HEAD_TOP, ROW = 230, 506, 70, 34
#: The heatmap's cell and the gap between cells (its first column is `label_left`).
CELL_W, CELL_H, GAP = 64, 26, 2
#: The ladder's panel slot, its plot's offset and size inside the slot, and panels per row.
SLOT_W, SLOT_H, PLOT_X, PLOT_W, PLOT_H, PER_ROW = 178, 174, 34, 120, 90, 4
#: Estimated width of one character at 13px, for sizing label columns to the longest model id.
CHAR_W = 7.2
#: The German line of the ladder sits this far below the English one so that equal values both show.
DE_NUDGE = 1.5

#: The opaque rounded surface behind a fixed-theme chart (the auto chart stays transparent).
SURFACES = {"light": "#ffffff", "dark": "#191919"}
SURFACE_RADIUS = 8

_FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


#: The rules that carry a colour role, `{role}` filled with the theme's literal value (R215).
_COLOURED = (
    ".t{{fill:{ink}}}.title{{fill:{ink}}}.tick{{fill:{ink2}}}.note{{fill:{ink2}}}"
    ".grid{{stroke:{grid}}}.axis{{stroke:{axis}}}.dot{{stroke:{ring}}}"
    ".dot.en,.key.en{{fill:{en}}}.dot.de,.key.de{{fill:{de}}}"
    ".line.en,.whisker.en{{stroke:{en}}}.line.de,.whisker.de{{stroke:{de}}}"
)


#: The outcome chart's fills (R216), in `outcomes.OUTCOMES` order: the reference categorical
#: palette's first seven slots in order, validated as adjacent pairs of a stack in both modes.
OUTCOME_ROLES = (
    ("pass", "#257de0", "#338ced"),
    ("rule_broken", "#f47230", "#e76624"),
    ("length_missed", "#00b894", "#00a888"),
    ("no_answer", "#f2a600", "#d28e05"),
    ("truncated", "#ee7fac", "#e24d8b"),
    ("call_error", "#008a17", "#0aac23"),
    ("refused", "#6a4ce2", "#9887ef"),
)


def _colours(dark: bool, fills: tuple[tuple[str, str, str], ...] = ()) -> str:
    rules = _COLOURED.format(**{name: d if dark else lt for name, lt, d in ROLES})
    return rules + "".join(
        f".seg.{name},.swatch.{name}{{fill:{d if dark else lt}}}" for name, lt, d in fills
    )


def _css(theme: Theme = "auto", fills: tuple[tuple[str, str, str], ...] = ()) -> str:
    colours = _colours(theme == "dark", fills)
    if theme == "auto":
        colours += f"@media (prefers-color-scheme: dark){{{_colours(True, fills)}}}"
    return (
        f"svg{{font-family:{_FONT};font-size:13px}}"
        ".title{font-size:15px;font-weight:600}"
        ".tick{font-size:12px;font-variant-numeric:tabular-nums}"
        ".grid,.axis{stroke-width:1}.dot{stroke-width:2}"
        ".line,.whisker{fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}"
        ".cell rect{stroke:none}.cell text{font-size:12px;font-variant-numeric:tabular-nums}"
        + colours
    )


#: A diamond's half-diagonal against a circle's radius, so the two marks cover about the same area.
DIAMOND = 1.25


def _mark(cls: str, lang: str, cx: float, cy: float, r: float, rest: str = "") -> str:
    """An English circle or a German diamond (R215) centred on (cx, cy); `rest` is the mark's
    further attributes and content, ending `>...` (an empty `rest` closes the element)."""
    if lang == "de":
        h = r * DIAMOND
        corners = ((cx, cy - h), (cx + h, cy), (cx, cy + h), (cx - h, cy))
        points = " ".join(f"{_n(x)},{_n(y)}" for x, y in corners)
        head, tag = f'<polygon class="{cls} {lang}" points="{points}"', "polygon"
    else:
        head, tag = (
            f'<circle class="{cls} {lang}" cx="{_n(cx)}" cy="{_n(cy)}" r="{_n(r)}"',
            "circle",
        )
    return f"{head}{rest}</{tag}>" if rest else f"{head}/>"


def _n(value: float) -> str:
    """A coordinate with at most one decimal."""
    text = f"{value:.1f}"
    text = text[:-2] if text.endswith(".0") else text
    return "0" if text == "-0" or text == "-0.0" else text


def _text(x: float, y: float, content: str, cls: str, anchor: str = "start") -> str:
    return (
        f'<text class="{cls}" x="{_n(x)}" y="{_n(y)}" text-anchor="{anchor}" '
        f'dominant-baseline="central">{escape(content)}</text>'
    )


def _line(x1: float, y1: float, x2: float, y2: float, cls: str) -> str:
    return f'<line class="{cls}" x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}"/>'


def label_left(models: list[str]) -> int:
    """The x of a chart's first column: room for the longest model id (never less than the
    default `HEAD_LEFT`), with the page margin and a gap."""
    longest = max((len(m) for m in models), default=0)
    return max(HEAD_LEFT, math.ceil(24 + CHAR_W * longest + 12))


def _document(
    width: float,
    height: float,
    title: str,
    desc: str,
    body: list[str],
    theme: Theme = "auto",
    fills: tuple[tuple[str, str, str], ...] = (),
) -> str:
    # A fixed theme paints its own page: the viewer's background may be the other scheme's.
    surface = (
        [
            f'<rect width="{_n(width)}" height="{_n(height)}" rx="{SURFACE_RADIUS}" '
            f'fill="{SURFACES[theme]}"/>'
        ]
        if theme != "auto"
        else []
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_n(width)}" height="{_n(height)}" '
        f'viewBox="0 0 {_n(width)} {_n(height)}" role="img" aria-labelledby="title desc">\n'
        f"<style>{_css(theme, fills)}</style>\n"
        f'<title id="title">{escape(title)}</title>\n'
        f'<desc id="desc">{escape(desc)}</desc>\n' + "\n".join(surface + body) + "\n</svg>\n"
    )


def _interval(mean: float, low: float, high: float) -> str:
    return f"{mean:.3f} ({low:.3f}-{high:.3f})"


def _unique(headlines: Rows) -> None:
    seen: set[tuple[str, str]] = set()
    for row in headlines:
        key = (row["model_id"], row["lang"])
        if key in seen:
            raise ValueError(f"two headline rows for {key[0]} ({key[1]})")
        seen.add(key)


def model_order(headlines: Rows) -> list[str]:
    """Descending by the mean of the model's headlines over the languages it has, ties by model
    id (R215). The mean only orders the rows: no chart or table shows it as a score."""
    _unique(headlines)
    means: dict[str, dict[str, float]] = {}
    for row in headlines:
        means.setdefault(row["model_id"], {})[row["lang"]] = row["mean"]
    return sorted(means, key=lambda m: (-sum(means[m].values()) / len(means[m]), m))


def _languages(headlines: Rows) -> list[str]:
    present = {row["lang"] for row in headlines}
    return [lang for lang in LANGUAGES if lang in present]


def _set_of(headlines: Rows) -> dict[str, str]:
    return {row["lang"]: str(row["headline_set"]) for row in headlines}


def _legend(y: float, langs: list[str], sets: dict[str, str], left: float) -> list[str]:
    """A dot and the language's name (with its headline set when known) per language."""
    parts: list[str] = []
    x = float(left)
    for lang in langs:
        label = LANGUAGE_NAMES[lang]
        if lang in sets:
            label += f" (headline set {sets[lang]})"
        parts.append(_mark("key", lang, x + 5, y, 5))
        parts.append(_text(x + 16, y, label, "note"))
        x += 16 + 7.2 * len(label) + 24
    return parts


def headline_chart(headlines: Rows, theme: Theme = "auto") -> str:
    """The headline per model with its interval, English and German side by side."""
    order = model_order(headlines)
    by = {(row["model_id"], row["lang"]): row for row in headlines}
    langs = _languages(headlines)
    sets = _set_of(headlines)
    plot_bottom = HEAD_TOP + len(order) * ROW
    left = label_left(order)

    def x_of(value: float) -> float:
        return left + value * HEAD_WIDTH

    protocols = sorted({str(row["protocol"]) for row in headlines if row.get("protocol")})
    if not protocols:
        which = ""
    elif len(protocols) == 1:
        which = f", protocol {protocols[0]}"
    else:
        which = f", protocols {', '.join(protocols[:-1])} and {protocols[-1]}"
    body = [_text(24, 24, f"denckring-bench{which}", "title")]
    if len(langs) > 1:
        body += _legend(46, langs, sets, left)
    for tick in (0, 0.25, 0.5, 0.75, 1):
        x = x_of(tick)
        body.append(_line(x, HEAD_TOP, x, plot_bottom, "grid"))
        body.append(_text(x, plot_bottom + 16, f"{tick:g}", "tick", "middle"))
    body.append(_line(left, plot_bottom, left + HEAD_WIDTH, plot_bottom, "axis"))
    body.append(
        _text(
            left + HEAD_WIDTH / 2,
            plot_bottom + 38,
            "Strict pass@1, mean over the five headline suites (95% bootstrap interval)",
            "note",
            "middle",
        )
    )
    for i, model in enumerate(order):
        cy = HEAD_TOP + i * ROW + ROW / 2
        body.append(_text(left - 12, cy, model, "t", "end"))
        for lang, offset in (("en", -6), ("de", 6)):
            row = by.get((model, lang))
            if row is None:
                continue
            y = cy + offset
            shown = _interval(row["mean"], row["low"], row["high"])
            tip = f"{model}, {LANGUAGE_NAMES[lang]}: {shown}"
            body.append(
                f'<line class="whisker {lang}" x1="{_n(x_of(row["low"]))}" y1="{_n(y)}" '
                f'x2="{_n(x_of(row["high"]))}" y2="{_n(y)}"/>'
            )
            body.append(
                _mark(
                    "dot",
                    lang,
                    x_of(row["mean"]),
                    y,
                    4.5,
                    f" data-model={quoteattr(model)} data-lang={quoteattr(lang)} "
                    f'data-value="{float(row["mean"])!r}"><title>{escape(tip)}</title>',
                )
            )
    height = plot_bottom + 56
    desc = (
        f"Strict pass@1 per model, the mean over the five headline suites with its 95% "
        f"bootstrap interval, for {_names(langs)}; {len(order)} models, best first."
    )
    width = max(WIDTH, left + HEAD_WIDTH + 24)
    return _document(
        width, height, "denckring-bench headline per model and language", desc, body, theme
    )


def _names(langs: list[str]) -> str:
    return " and ".join(LANGUAGE_NAMES[lang] for lang in langs)


def _fill(value: float) -> tuple[str, str]:
    """The ramp colour of `value` in [0, 1] and the text colour that reads on it."""
    index = max(0, min(len(RAMP) - 1, round(value * (len(RAMP) - 1))))
    return RAMP[index], DARK_TEXT if index < FIRST_DARK_STEP else LIGHT_TEXT


def _column_label(x: float, y: float, suite: str) -> str:
    """A suite name rising from its column, slanted so neighbouring names do not touch."""
    return (
        f'<text class="tick" transform="translate({_n(x - 4)} {_n(y)}) rotate(-35)" '
        f'text-anchor="start">{escape(suite)}</text>'
    )


def suite_heatmap(headlines: Rows, theme: Theme = "auto") -> str:
    """Strict pass@1 per model and suite, one panel per language (English first)."""
    order = model_order(headlines)
    sets = _set_of(headlines)
    langs = _languages(headlines)
    left = label_left(order)
    body: list[str] = []
    y = 24.0
    for lang in langs:
        rows = {r["model_id"]: r for r in headlines if r["lang"] == lang}
        models = [m for m in order if m in rows]
        body.append(_text(24, y, f"{LANGUAGE_NAMES[lang]}, headline set {sets[lang]}", "title"))
        columns = [s for s in SUITE_COLUMNS if any(s in _by_suite(r, lang) for r in rows.values())]
        for c, suite in enumerate(columns):
            body.append(_column_label(left + c * (CELL_W + GAP) + CELL_W / 2, y + 56, suite))
        top = y + 66
        for r, model in enumerate(models):
            cy = top + r * (CELL_H + GAP)
            body.append(_text(left - 12, cy + CELL_H / 2, model, "t", "end"))
            found = _by_suite(rows[model], lang)
            for c, suite in enumerate(columns):
                if suite not in found:
                    continue
                s = found[suite]
                x = left + c * (CELL_W + GAP)
                fill, ink = _fill(s["strict_pass_at_1"])
                tip = (
                    f"{model}, {suite}, {LANGUAGE_NAMES[lang]}: "
                    f"{_interval(s['strict_pass_at_1'], s['low'], s['high'])}, "
                    f"{s['units']} units"
                )
                body.append(
                    f'<g class="cell" data-model={quoteattr(model)} data-lang={quoteattr(lang)} '
                    f'data-suite={quoteattr(suite)} data-value="{float(s["strict_pass_at_1"])!r}">'
                    f"<title>{escape(tip)}</title>"
                    f'<rect x="{_n(x)}" y="{_n(cy)}" width="{CELL_W}" height="{CELL_H}" rx="4" '
                    f'fill="{fill}"/>'
                    f'<text x="{_n(x + CELL_W / 2)}" y="{_n(cy + CELL_H / 2)}" '
                    f'text-anchor="middle" dominant-baseline="central" fill="{ink}">'
                    f"{s['strict_pass_at_1']:.2f}</text></g>"
                )
        y = top + len(models) * (CELL_H + GAP) + 34
    desc = (
        f"Strict pass@1 per model and suite for {_names(langs)}, one panel per language; "
        "darker blue is a higher pass rate."
    )
    width = max(WIDTH, left + 5 * (CELL_W + GAP) + 24)
    return _document(
        width, y - 10, "denckring-bench strict pass@1 per model and suite", desc, body, theme
    )


def _by_suite(row: dict[str, Any], lang: str) -> dict[str, dict[str, Any]]:
    """A headline row's suites by column name (a German label's `-de` suffix removed)."""
    suffix = "" if lang == "en" else f"-{lang}"
    return {s["suite"].removesuffix(suffix) if suffix else s["suite"]: s for s in row["suites"]}


def ladder_rates(answers: Rows) -> dict[tuple[str, str], dict[int, tuple[int, int]]]:
    """(model, language) -> target words -> (strict passes, units) over the lipogram-length
    answers, controls left out. Raises `ValueError` if one (model, language) has answers at
    two reasoning levels (the chart would pool them)."""
    rates: dict[tuple[str, str], dict[int, tuple[int, int]]] = {}
    levels: dict[tuple[str, str], Any] = {}
    suites = {suite: lang for lang, suite in LENGTH_SUITES.items()}
    for row in answers:
        lang = suites.get(row["suite"])
        if lang is None or row["is_control"]:
            continue
        key = (row["model_id"], lang)
        if levels.setdefault(key, row.get("reasoning")) != row.get("reasoning"):
            raise ValueError(f"answers for {key[0]} ({key[1]}) at more than one reasoning level")
        words = int(json.loads(row["instance"])["words"])
        passes, units = rates.setdefault(key, {}).get(words, (0, 0))
        rates[key][words] = (passes + bool(row["passed_strict"]), units + 1)
    return rates


def length_ladder(
    answers: Rows,
    order: list[str],
    sets: dict[str, str] | None = None,
    theme: Theme = "auto",
) -> str:
    """Strict pass rate at each target length, a panel per model (4 to a row), a line per
    language. `sets` names the headline set of each language for the legend, if known. The
    German line is drawn `DE_NUDGE` px lower, so equal values show both lines."""
    rates = ladder_rates(answers)
    lengths = sorted({w for per in rates.values() for w in per})
    langs = [lang for lang in LANGUAGES if any(k[1] == lang for k in rates)]
    body = [_text(24, 24, "Lipograms at length: strict pass rate by target word count", "title")]
    if len(langs) > 1:
        body += _legend(46, langs, sets or {}, HEAD_LEFT)
    longest = max((len(m) for m in order), default=0)
    slot_w = max(SLOT_W, math.ceil(PLOT_X + CHAR_W * longest + 12))

    def x_of(index: int) -> float:
        return PLOT_X + (index + 0.5) * PLOT_W / max(len(lengths), 1)

    def y_of(value: float, lang: str = "en") -> float:
        return PLOT_H - value * PLOT_H + (DE_NUDGE if lang == "de" else 0)

    for i, model in enumerate(order):
        ox = 24 + (i % PER_ROW) * slot_w
        oy = 66 + (i // PER_ROW) * SLOT_H
        panel = [_text(PLOT_X, 0, model, "t")]
        panel.append(f'<g transform="translate({_n(0)} {_n(26)})">')
        for tick in (0, 0.5, 1):
            panel.append(_line(PLOT_X, y_of(tick), PLOT_X + PLOT_W, y_of(tick), "grid"))
            panel.append(_text(PLOT_X - 6, y_of(tick), f"{tick:g}", "tick", "end"))
        panel.append(_line(PLOT_X, PLOT_H, PLOT_X + PLOT_W, PLOT_H, "axis"))
        for j, words in enumerate(lengths):
            panel.append(_text(x_of(j), PLOT_H + 14, str(words), "tick", "middle"))
        for lang in langs:
            per = rates.get((model, lang))
            if not per:
                continue
            points = [(j, w) for j, w in enumerate(lengths) if w in per]
            coords = " ".join(
                f"{_n(x_of(j))},{_n(y_of(per[w][0] / per[w][1], lang))}" for j, w in points
            )
            panel.append(f'<polyline class="line {lang}" points="{coords}"/>')
            for j, w in points:
                passes, units = per[w]
                rate = passes / units
                tip = (
                    f"{model}, {LANGUAGE_NAMES[lang]}, {w} words: {rate:.3f} "
                    f"({passes} of {units} units)"
                )
                panel.append(
                    _mark(
                        "dot",
                        lang,
                        x_of(j),
                        y_of(rate, lang),
                        3.5,
                        f" data-model={quoteattr(model)} data-lang={quoteattr(lang)} "
                        f'data-words="{w}" data-value="{float(rate)!r}">'
                        f"<title>{escape(tip)}</title>",
                    )
                )
        panel.append("</g>")
        body.append(f'<g transform="translate({_n(ox)} {_n(oy + 8)})">' + "".join(panel) + "</g>")
    rows = -(-len(order) // PER_ROW)
    height = 66 + rows * SLOT_H + 10
    names = _names(langs) if langs else "no language"
    desc = (
        f"Strict pass rate of the lipogram-length suite at each target word count, "
        f"one panel per model, for {names}."
    )
    if len(langs) > 1:
        desc += f" The German line is drawn {DE_NUDGE:g}px lower so that equal values both show."
    width = max(WIDTH, 48 + PER_ROW * slot_w)
    return _document(
        width,
        height,
        "Lipograms at length: strict pass rate by target word count",
        desc,
        body,
        theme,
    )


OUTCOMES_FILE = "outcomes.svg"
#: The outcome chart: a panel's bar length, the gap between panels, a row's height, a bar's.
BAR_W, PANEL_GAP, BAR_ROW, BAR_H = 250, 28, 26, 16
#: The 2px surface gap between touching segments.
SEG_GAP = 2


def _swatch_legend(y: float, left: float, width: float) -> tuple[list[str], float]:
    """A swatch and a label per outcome, wrapped to `width`; the parts and the y after it."""
    parts: list[str] = []
    x = left
    for name, label in outcomes.OUTCOMES:
        room = 16 + CHAR_W * len(label) + 20
        if x + room > width and x > left:
            x, y = left, y + 20
        parts.append(
            f'<rect class="swatch {name}" x="{_n(x)}" y="{_n(y - 5)}" width="10" height="10" '
            'rx="2"/>'
        )
        parts.append(_text(x + 16, y, label, "note"))
        x += room
    return parts, y


def _count(headlines: Rows) -> str:
    """The number of suites per headline row, as words if all rows agree ("five")."""
    counts = sorted({len(row["suites"]) for row in headlines})
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    return " or ".join(words.get(n, str(n)) for n in counts)


def outcome_chart(headlines: Rows, answers: Rows, theme: Theme = "auto") -> str:
    """What became of each answer (R216): per model and language, a bar of the outcome shares,
    each the mean over the headline's suites; the `pass` segment is the headline."""
    order = model_order(headlines)
    rows = {(r["model_id"], r["lang"]): r for r in outcomes.breakdown(headlines, answers)}
    langs = _languages(headlines)
    sets = _set_of(headlines)
    left = label_left(order)
    width = max(WIDTH, left + len(langs) * (BAR_W + PANEL_GAP) + 24 - PANEL_GAP)
    body = [_text(24, 24, "What became of each answer", "title")]
    legend, y = _swatch_legend(50, left, width - 24)
    body += legend
    head_y = y + 30
    top = head_y + 18
    for p, lang in enumerate(langs):
        x0 = left + p * (BAR_W + PANEL_GAP)
        body.append(_text(x0, head_y, f"{LANGUAGE_NAMES[lang]}, headline set {sets[lang]}", "t"))
        for i, model in enumerate(order):
            cy = top + i * BAR_ROW + BAR_ROW / 2
            if p == 0:
                body.append(_text(left - 12, cy, model, "t", "end"))
            row = rows.get((model, lang))
            if row is None:
                continue
            x = x0
            for name, label in outcomes.OUTCOMES:
                share = row["shares"][name]
                w = share * BAR_W
                if w >= SEG_GAP + 0.5:
                    tip = f"{model}, {LANGUAGE_NAMES[lang]}: {label} {share:.3f}"
                    body.append(
                        f'<rect class="seg {name}" x="{_n(x)}" y="{_n(cy - BAR_H / 2)}" '
                        f'width="{_n(w - SEG_GAP)}" height="{BAR_H}" rx="2" '
                        f"data-model={quoteattr(model)} data-lang={quoteattr(lang)} "
                        f'data-outcome="{name}" data-value="{float(share)!r}">'
                        f"<title>{escape(tip)}</title></rect>"
                    )
                x += w
        bottom = top + len(order) * BAR_ROW
        for tick in (0, 0.5, 1):
            body.append(_text(x0 + tick * BAR_W, bottom + 12, f"{tick:g}", "tick", "middle"))
    bottom = top + len(order) * BAR_ROW
    body.append(
        _text(
            left,
            bottom + 36,
            f"Share of answers, mean over the {_count(headlines)} headline suites; "
            "Pass is the headline",
            "note",
        )
    )
    desc = (
        f"Per model and language ({_names(langs)}), the shares of the answers that passed, broke "
        "a rule, missed a length, gave no usable answer, were cut off at the token budget, failed "
        f"as a call or were refused; {len(order)} models in the headline chart's order."
    )
    return _document(
        width, bottom + 52, "denckring-bench outcomes per model", desc, body, theme, OUTCOME_ROLES
    )


def draw(headlines: Rows, answers: Rows, theme: Theme = "auto") -> dict[str, str]:
    """The three charts drawn from any rows by file name (the outcome chart is `draw_all`'s), in
    `theme` ("auto" follows the viewer's colour scheme;
    "light" and "dark" fix the colours and carry no media query)."""
    order = model_order(headlines)
    return {
        HEADLINE_FILE: headline_chart(headlines, theme),
        SUITES_FILE: suite_heatmap(headlines, theme),
        LADDER_FILE: length_ladder(answers, order, _set_of(headlines), theme),
    }


def variant_name(name: str, theme: Theme) -> str:
    """`headline.svg` -> `headline-dark.svg` for a fixed theme; the auto file keeps its name."""
    return name if theme == "auto" else name.removesuffix(".svg") + f"-{theme}.svg"


def draw_all(headlines: Rows, answers: Rows) -> dict[str, str]:
    """The three charts and the outcome chart (R216) in all three themes (twelve files). The
    outcome chart needs every headline suite's answers, which `outcomes.breakdown` checks against
    the headline: a published dataset has them."""
    drawn = {
        variant_name(name, theme): svg
        for theme in THEMES
        for name, svg in draw(headlines, answers, theme).items()
    }
    for theme in THEMES:
        drawn[variant_name(OUTCOMES_FILE, theme)] = outcome_chart(headlines, answers, theme)
    return drawn


def _read_jsonl(path: Path) -> Rows:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read(directory: Path) -> tuple[Rows, Rows]:
    """(headlines, answers) of an exported dataset directory; `FileNotFoundError` if a table is
    missing."""
    return _read_jsonl(directory / "headlines.jsonl"), _read_jsonl(directory / "answers.jsonl")
