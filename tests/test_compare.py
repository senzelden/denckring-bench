"""The paired comparison of two subjects (spec D16, ruling R179): `compare`,
`headline_difference` and `report --compare`. No network."""

import re
from pathlib import Path

import pytest
from test_headline import _fake_path
from typer.testing import CliRunner

from denckring_bench.cli import _compare_line, app
from denckring_bench.compare import (
    SuiteComparison,
    UnknownSubject,
    compare,
    headline_difference,
    headline_gaps,
    resolve_subject,
)
from denckring_bench.headline import HeadlineSet
from denckring_bench.manifest import Aggregates, RunResult
from denckring_bench.mint import Instance
from denckring_bench.pooling import PooledSuite, pool
from denckring_bench.protocol import versions
from denckring_bench.reasoning import Level
from denckring_bench.stats import cluster_bootstrap_interval, mcnemar_exact_p
from denckring_bench.turns import is_conversation

FP = "0123456789abcdef"


def _suite(
    model: str,
    label: str,
    units: list[float],
    keys: list[str],
    rows: list[str] | None = None,
    level: Level | None = "high",
    fp: str = FP,
) -> PooledSuite:
    return PooledSuite(
        model_id=model,
        level=level,
        label=label,
        seeds=(1,),
        aggregates=Aggregates.from_records([]),
        units=units,
        unit_keys=keys,
        unit_rows=rows if rows is not None else ["row"] * len(units),
        strict=sum(units) / len(units) if units else None,
        strict_low=None,
        strict_high=None,
        per_seed_strict={1: None},
        fingerprint=fp,
        backend="fake",
        departures=(),
        departures_by_protocol=dict.fromkeys(versions(), ()),
    )


def _set(*labels: str) -> HeadlineSet:
    return HeadlineSet(
        version="1", provisional=True, suites=dict.fromkeys(labels, FP), reference_models=("a", "b")
    )


T, F = True, False


def _only(comparisons: list[SuiteComparison], label: str) -> SuiteComparison:
    [found] = [c for c in comparisons if c.label == label]
    return found


def test_units_pair_by_key_and_the_unshared_are_counted() -> None:
    a = _suite("a", "s", [T, T, F, T], ["k1", "k2", "k3", "ka"])
    b = _suite("b", "s", [F, T, F, T, F], ["k3", "k1", "k2", "kb", "kc"])
    [c] = compare("a@high", "b@high", [a, b])
    assert (c.label, c.shared, c.only_a, c.only_b) == ("s", 3, 1, 2)
    # Paired (a, b): k1 (T, T), k2 (T, F), k3 (F, F).
    assert c.a == pytest.approx(2 / 3) and c.b == pytest.approx(1 / 3)
    assert c.difference == pytest.approx((0 + 1 + 0) / 3)


def test_the_difference_is_the_mean_paired_difference() -> None:
    a = _suite("a", "s", [T, F, T, T, F, F], [f"k{i}" for i in range(6)])
    b = _suite("b", "s", [F, F, T, F, T, F], [f"k{i}" for i in range(6)])
    [c] = compare("a@high", "b@high", [a, b])
    paired = list(zip(a.units, b.units, strict=True))
    assert c.difference == pytest.approx(sum(x - y for x, y in paired) / len(paired))


def test_repeated_keys_pair_by_occurrence() -> None:
    # A fixture suite's seeds mint one key several times: the k-th occurrence in A pairs with
    # the k-th in B.
    a = _suite("a", "s", [T, F, T], ["k", "k", "j"])
    b = _suite("b", "s", [T, T, F], ["k", "j", "j"])
    [c] = compare("a@high", "b@high", [a, b])
    assert (c.shared, c.only_a, c.only_b) == (2, 1, 1)
    # Pairs: k#0 (T, T), j#0 (T, T); A's k#1 and B's j#1 are unpaired.
    assert c.difference == 0.0 and c.discordant == (0, 0)


def test_mcnemar_uses_the_discordant_pairs() -> None:
    keys = [f"k{i}" for i in range(10)]
    a = _suite("a", "s", [T, T, T, T, T, F, F, T, F, F], keys)
    b = _suite("b", "s", [F, F, F, F, T, T, F, T, F, F], keys)
    [c] = compare("a@high", "b@high", [a, b])
    assert c.discordant == (4, 1)
    assert c.mcnemar_p == mcnemar_exact_p(4, 1)


def test_mcnemar_is_left_out_unless_every_unit_is_one_sample() -> None:
    a = _suite("a", "s", [T, T], ["k1", "k2"])
    b = _suite("b", "s", [F, T], ["k1", "k2"])
    # Units are floats from K > 1 (R180): a mean of samples, not a verdict.
    a = a.model_copy(update={"units": [0.5, 1.0], "samples": 2})
    [c] = compare("a@high", "b@high", [a, b])
    assert c.difference == pytest.approx(0.25)
    assert c.mcnemar_p is None and c.discordant is None


def test_the_interval_is_a_cluster_bootstrap_over_rows() -> None:
    keys = [f"k{i}" for i in range(8)]
    rows = ["r1", "r1", "r2", "r2", "r2", "r3", "r3", "r4"]
    a = _suite("a", "s", [T, T, F, T, T, F, T, T], keys, rows)
    b = _suite("b", "s", [F, T, F, F, T, T, F, F], keys, rows)
    [c] = compare("a@high", "b@high", [a, b])
    clusters = [
        [(1.0, 0.0), (1.0, 1.0)],
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)],
        [(0.0, 1.0), (1.0, 0.0)],
        [(1.0, 0.0)],
    ]
    assert (c.low, c.high) == cluster_bootstrap_interval(clusters)
    assert c.low is not None and c.high is not None and c.difference is not None
    assert c.low <= c.difference <= c.high
    assert compare("a@high", "b@high", [a, b]) == [c]


def test_a_suite_with_no_shared_unit_has_no_difference() -> None:
    a = _suite("a", "s", [T], ["k1"])
    b = _suite("b", "s", [T, F], ["k2", "k3"])
    [c] = compare("a@high", "b@high", [a, b])
    assert (c.shared, c.only_a, c.only_b) == (0, 1, 2)
    assert (c.a, c.b, c.difference, c.low, c.high) == (None,) * 5
    assert c.mcnemar_p is None and c.discordant is None


def test_only_labels_both_have_are_compared_in_label_order() -> None:
    pooled = [
        _suite("a", "z", [T], ["k"]),
        _suite("a", "m", [T], ["k"]),
        _suite("a", "only-a", [T], ["k"]),
        _suite("b", "m", [F], ["k"]),
        _suite("b", "z", [F], ["k"]),
        _suite("b", "m", [T], ["k"], level="low"),
    ]
    assert [c.label for c in compare("a@high", "b@high", pooled)] == ["m", "z"]
    # Subjects are model@level (R177): b@low is another subject.
    [m] = compare("b@high", "b@low", pooled)
    assert m.difference == -1.0


def test_the_headline_difference_is_the_mean_of_the_chosen_suites() -> None:
    keys = [f"k{i}" for i in range(4)]
    pooled = [
        _suite("a", "chronogram", [T, T, T, F], keys, ["r1", "r1", "r2", "r2"]),
        _suite("b", "chronogram", [F, T, F, F], keys, ["r1", "r1", "r2", "r2"]),
        _suite("a", "vigilance", [T, F], keys[:2]),
        _suite("b", "vigilance", [T, T], keys[:2]),
        _suite("a", "lipograms", [T], ["k"]),
        _suite("b", "lipograms", [F], ["k"]),
    ]
    comparisons = compare("a@high", "b@high", pooled)
    head = headline_difference(comparisons, _set("chronogram", "vigilance"))
    assert head is not None and head.label == "headline v1"
    assert head.difference == pytest.approx((0.5 + -0.5) / 2)
    assert head.a == pytest.approx((0.75 + 0.5) / 2) and head.b == pytest.approx((0.25 + 1) / 2)
    assert (head.shared, head.only_a, head.only_b) == (6, 0, 0)
    assert head.low is not None and head.high is not None and head.difference is not None
    assert head.low <= head.difference <= head.high
    assert head == headline_difference(comparisons, _set("chronogram", "vigilance"))
    assert head.mcnemar_p is None and head.discordant is None


def test_one_chosen_suite_gives_that_suites_interval() -> None:
    keys = [f"k{i}" for i in range(6)]
    rows = ["r1", "r1", "r2", "r3", "r3", "r3"]
    pooled = [
        _suite("a", "chronogram", [T, F, T, T, F, T], keys, rows),
        _suite("b", "chronogram", [F, F, T, F, T, F], keys, rows),
    ]
    [c] = compare("a@high", "b@high", pooled)
    head = headline_difference([c], _set("chronogram"))
    assert head is not None and (head.low, head.high) == (c.low, c.high)


def test_no_headline_difference_without_every_chosen_suite_shared() -> None:
    pooled = [
        _suite("a", "chronogram", [T], ["k"]),
        _suite("b", "chronogram", [F], ["k"]),
        _suite("a", "vigilance", [T], ["k"]),
        _suite("b", "vigilance", [F], ["other"]),
    ]
    comparisons = compare("a@high", "b@high", pooled)
    assert (
        headline_difference(comparisons, _set("chronogram", "vigilance")) is None
    )  # vigilance shares no unit
    assert headline_difference(comparisons, _set("chronogram", "constraints-hard")) is None
    assert headline_difference(comparisons, _set("chronogram")) is not None


def test_turns_pairs_conversations(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, 1, m, "--suite", "turns", "--n", "2") for m in ("a", "b")]
    results = [RunResult.load(p) for p in paths]
    records = results[0].records
    conversations = sum(
        1 for r in records if isinstance(r.instance, Instance) and is_conversation(r.instance)
    )
    turns = conversations + sum(len(r.later_turns or []) for r in records)
    # Controls are not units, and a conversation is one unit however many turns it has.
    assert conversations < len(records) and conversations < turns
    [c] = compare("a@high", "b@high", pool(results))
    assert c.label == "turns" and c.shared == conversations
    assert (c.only_a, c.only_b, c.difference) == (0, 0, 0.0)


# --- fingerprints and subjects ----------------------------------------------------------------

OTHER = "fedcba9876543210"


def test_a_label_under_different_fingerprints_is_not_paired() -> None:
    pooled = [
        _suite("a", "s", [T, F], ["k1", "k2"]),
        _suite("b", "s", [F, F], ["k1", "k2"], fp=OTHER),
    ]
    [c] = compare("a@high", "b@high", pooled)
    assert (c.fingerprint_a, c.fingerprint_b) == (FP, OTHER) and c.mismatched
    assert (c.shared, c.difference, c.low, c.high, c.mcnemar_p) == (0, None, None, None, None)


def test_no_headline_difference_off_the_sets_fingerprint() -> None:
    pooled = [
        _suite("a", "chronogram", [T], ["k"]),
        _suite("b", "chronogram", [F], ["k"]),
        _suite("a", "vigilance", [T], ["k"], fp=OTHER),
        _suite("b", "vigilance", [F], ["k"], fp=OTHER),
    ]
    comparisons = compare("a@high", "b@high", pooled)
    # The subjects agree on vigilance, but not with the set (as headline.headline).
    assert not comparisons[1].mismatched and comparisons[1].shared == 1
    chosen = _set("chronogram", "vigilance", "lipograms")
    assert headline_difference(comparisons, chosen) is None
    assert headline_gaps(comparisons, chosen) == {
        "missing": ("lipograms",),
        "mismatched": ("vigilance",),
    }
    assert headline_gaps(comparisons, _set("chronogram")) == {}


def _v3(*labels: str) -> HeadlineSet:
    return HeadlineSet(
        version="3",
        provisional=False,
        suites=dict.fromkeys(labels, FP),
        reference_models=("a", "b"),
        protocol="1",
    )


def test_no_headline_difference_off_the_sets_protocol() -> None:  # R161, as headline.headline
    off = dict.fromkeys(versions(), ("max_tokens 16000, not 32000",))
    pooled = [
        _suite("a", "chronogram", [T], ["k"]),
        _suite("b", "chronogram", [F], ["k"]).model_copy(
            update={"departures": off[versions()[-1]], "departures_by_protocol": off}
        ),
        _suite("a", "vigilance", [T], ["k"]),
        _suite("b", "vigilance", [F], ["k"]),
    ]
    comparisons = compare("a@high", "b@high", pooled)
    # The per-suite line is descriptive: still paired.
    assert comparisons[0].shared == 1 and comparisons[0].difference == 1.0
    assert headline_difference(comparisons, _v3("chronogram", "vigilance")) is None
    assert headline_gaps(comparisons, _v3("chronogram", "vigilance")) == {
        "off protocol": ("chronogram (b@high)",)
    }
    assert headline_difference(comparisons, _v3("vigilance")) is not None
    # A set with no protocol judges none (versions before "3").
    assert headline_difference(comparisons, _set("chronogram", "vigilance")) is not None


def test_a_plain_model_id_resolves_to_its_only_subject() -> None:
    pooled = [
        _suite("a", "s", [T], ["k"]),
        _suite("f", "s", [T], ["k"], level=None),
        _suite("m", "s", [T], ["k"], level="high"),
        _suite("m", "s", [T], ["k"], level="low"),
    ]
    assert resolve_subject("a", pooled) == "a@high"
    assert resolve_subject("a@high", pooled) == "a@high"
    assert resolve_subject("f", pooled) == "f"
    with pytest.raises(UnknownSubject, match=r"m has several subjects \(m@high, m@low\)"):
        resolve_subject("m", pooled)
    with pytest.raises(UnknownSubject, match="no subject x; subjects present: a@high, f, m@high"):
        resolve_subject("x", pooled)


# --- report --compare -----------------------------------------------------------------------


def test_report_compare_prints_one_line_per_suite_and_the_headline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [_fake_path(tmp_path, 1, m, "--suite", "vigilance") for m in ("a", "b")]
    [vigilance] = {s.fingerprint for s in pool([RunResult.load(p) for p in paths])}
    chosen = HeadlineSet(
        version="1", provisional=True, suites={"vigilance": vigilance}, reference_models=("a", "b")
    )
    monkeypatch.setattr("denckring_bench.cli.headline.load_sets", lambda: {"en": chosen})
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--compare", "a@high", "b@high"])
    assert out.exit_code == 0, out.output
    lines = out.output.splitlines()
    assert re.fullmatch(
        r"compare a@high - b@high vigilance: shared=\d+ \(only A=0, only B=0\) "
        r"A=\d\.\d{3} B=\d\.\d{3} difference=\+0\.000 \(\+0\.000\.\.\+0\.000\) "
        r"McNemar p=1 \(discordant 0/0\)",
        lines[-2],
    )
    assert re.fullmatch(
        r"compare a@high - b@high headline v1: shared=\d+ \(only A=0, only B=0\) "
        r"A=\d\.\d{3} B=\d\.\d{3} difference=\+0\.000 \(\+0\.000\.\.\+0\.000\)",
        lines[-1],
    )


def test_report_compare_says_when_a_suite_shares_no_unit(tmp_path: Path) -> None:
    paths = [
        _fake_path(tmp_path, 1, "a", "--suite", "vigilance"),
        _fake_path(tmp_path, 2, "b", "--suite", "vigilance"),
    ]
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--compare", "a@high", "b@high"])
    assert out.exit_code == 0, out.output
    assert re.search(
        r"^compare a@high - b@high vigilance: no shared units \(only A=\d+, only B=\d+\)$",
        out.output,
        re.MULTILINE,
    )


def test_report_compare_prints_different_fingerprints(tmp_path: Path) -> None:
    paths = [
        _fake_path(tmp_path, 1, "a", "--suite", "vigilance"),
        _fake_path(tmp_path, 1, "b", "--suite", "vigilance", "--n", "2"),
    ]
    a, b = (s.fingerprint for s in pool([RunResult.load(p) for p in paths]))
    assert a != b
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--compare", "a", "b"])
    assert out.exit_code == 0, out.output
    assert f"compare a@high - b@high vigilance: different fingerprints (A={a} B={b})" in (
        out.output.splitlines()
    )


def test_report_compare_says_why_there_is_no_headline_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [_fake_path(tmp_path, 1, m, "--suite", "vigilance") for m in ("a", "b")]
    monkeypatch.setattr(
        "denckring_bench.cli.headline.load_sets", lambda: {"en": _set("vigilance", "chronogram")}
    )
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--compare", "a", "b"])
    assert out.exit_code == 0, out.output
    assert out.output.splitlines()[-1] == (
        "compare a@high - b@high headline v1: none (missing: chronogram; mismatched: vigilance)"
    )


def test_report_compare_names_the_subject_off_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [
        _fake_path(tmp_path, 1, "a", "--suite", "vigilance"),
        _fake_path(tmp_path, 1, "b", "--suite", "vigilance", "--max-tokens", "16000"),
    ]
    [fp] = {s.fingerprint for s in pool([RunResult.load(p) for p in paths])}
    chosen = HeadlineSet(
        version="3",
        provisional=False,
        suites={"vigilance": fp},
        reference_models=("a", "b"),
        protocol="1",
    )
    monkeypatch.setattr("denckring_bench.cli.headline.load_sets", lambda: {"en": chosen})
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--compare", "a", "b"])
    assert out.exit_code == 0, out.output
    lines = out.output.splitlines()
    assert lines[-2].startswith("compare a@high - b@high vigilance: shared=")
    assert (
        lines[-1] == "compare a@high - b@high headline v3: none (off protocol: vigilance (b@high))"
    )


def test_report_compare_refuses_one_subject_twice(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, 1, m, "--suite", "vigilance") for m in ("a", "b")]
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--compare", "a", "a@high"])
    assert out.exit_code == 2
    assert "error: --compare names the same subject twice (a@high)" in out.output
    assert "model=" not in out.output


def test_report_compare_refuses_an_unknown_subject(tmp_path: Path) -> None:
    paths = [_fake_path(tmp_path, 1, m, "--suite", "vigilance") for m in ("b", "a")]
    out = CliRunner().invoke(app, ["report", *map(str, paths), "--compare", "a@high", "c"])
    assert out.exit_code == 2
    assert "error: no subject c; subjects present: a@high, b@high" in out.output
    assert "model=" not in out.output


def test_a_comparisons_mcnemar_p_prints_to_three_figures() -> None:
    # Final review: the comparison line formats p like every other p (`cli._p`), so a small one
    # keeps three figures.
    c = SuiteComparison(
        label="x", shared=2, only_a=0, only_b=0, a=1.0, b=0.0, difference=1.0, low=0.5,
        high=1.0, mcnemar_p=0.000123456, discordant=(2, 0),
    )  # fmt: skip
    assert "McNemar p=0.000123 (discordant 2/0)" in _compare_line("a", "b", c)
