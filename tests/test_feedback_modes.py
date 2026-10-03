"""Feedback modes for repair (spec D11 §4): `located`, `count`, `blind`. FakeModel only."""

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from denckring import Report, Violation
from pydantic import ValidationError
from typer.testing import CliRunner

from denckring_bench.chronograms import chronogram_rows
from denckring_bench.cli import app
from denckring_bench.composition import Composite, Task
from denckring_bench.fakes import (
    breaking_fake,
    golden_fake,
    locating_fake,
    overshoot_fake,
    stray_letter_fake,
    witness_fake,
)
from denckring_bench.levels import LengthVerdict
from denckring_bench.lipograms import lipogram_rows
from denckring_bench.lipograms import witness as lipogram_witness
from denckring_bench.manifest import InstanceRecord, Manifest, RunResult
from denckring_bench.mint import Instance, mintable_pool
from denckring_bench.models import FakeModel, Model, SamplingParams
from denckring_bench.prompts import (
    _FEEDBACK_MODES,
    _FENCE_INSTRUCTION,
    _FORMAT_FEEDBACK,
    COMPOSITE_TEMPLATE_VERSION,
    FEEDBACK_MODE_TEMPLATE_VERSION,
    FEEDBACK_MODES,
    FEEDBACK_TEMPLATE_VERSION,
    MAX_FEEDBACK_VIOLATIONS,
    TRANSFORM_TEMPLATE_VERSION,
    FeedbackMode,
    is_feedback,
    render_composite_feedback,
    render_feedback,
    render_format_feedback,
    render_prompt,
    render_transform_feedback,
)
from denckring_bench.run import plan_instances, run
from denckring_bench.templates import Ladder, Suite
from denckring_bench.tiers import Row
from denckring_bench.transforms import transform_rows
from denckring_bench.vigilance import vigilance_rows

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 3, tzinfo=UTC)
FENCE = _FENCE_INSTRUCTION["en"]
BLIND = _FEEDBACK_MODES["en"]["blind"]


def _report(violations: list[Violation], score: float = 0.25, pid: str = "lipogram") -> Report:
    return Report(procedure=pid, satisfied=False, score=score, violations=violations)


LETTER = Violation(rule="letter", found="e", expected="no 'e'", offset=3)
COUNT = Violation(rule="count", found="", expected="14 lines")
SHORT = LengthVerdict(words=75, floor=300, met=False)


# --- the text, pinned to its version (D6-style guard) ----------------------------------------


def test_count_and_blind_text_is_pinned_to_its_version() -> None:
    report = _report([LETTER, LETTER, COUNT], score=0.5)
    met = Report(procedure="tautogram", satisfied=True, score=1.0, violations=[])
    assert (
        FEEDBACK_MODE_TEMPLATE_VERSION,
        _FEEDBACK_MODES,
        render_feedback(report, "en", SHORT, "count"),
        render_transform_feedback(report, "en", "count"),
        render_composite_feedback([met, report], "en", SHORT, "count"),
        render_feedback(report, "en", SHORT, "blind"),
    ) == (
        "1",
        {
            "en": {
                "blind": (
                    "A checker found that your text does not meet the task. Find what is wrong "
                    "and revise it."
                ),
                "count_one": "- rule {rule}: 1 violation",
                "count_many": "- rule {rule}: {count} violations",
            }
        },
        "A checker found that your text does not meet the constraint. Revise it.\n"
        "Score: 0.125 (1.000 means the constraint is met).\n"
        "- rule below_word_floor: 1 violation\n"
        "- rule letter: 2 violations\n"
        "- rule count: 1 violation\n"
        "\n" + FENCE,
        "A checker found that your text does not follow the rule. Revise it.\n"
        "Score: 0.500 (1.000 means the rule is followed exactly).\n"
        "- rule letter: 2 violations\n"
        "- rule count: 1 violation\n"
        "\n" + FENCE,
        "A checker found that your text does not meet every constraint. Revise it.\n"
        "Score: 0.125 (1.000 means every constraint is met).\n"
        "- rule below_word_floor: 1 violation\n"
        "Constraint 1: met.\n"
        "Constraint 2: not met, score 0.500.\n"
        "- rule letter: 2 violations\n"
        "- rule count: 1 violation\n"
        "\n" + FENCE,
        BLIND + "\n\n" + FENCE,
    ), "count or blind feedback changed: bump FEEDBACK_MODE_TEMPLATE_VERSION and update this pin"


def test_located_is_the_default_and_its_versions_do_not_move() -> None:
    """Ruling R113: the modes are versioned apart, so located text and its versions stay."""
    assert (FEEDBACK_TEMPLATE_VERSION, TRANSFORM_TEMPLATE_VERSION, COMPOSITE_TEMPLATE_VERSION) == (
        "5",
        "4",
        "1",
    )
    report = _report([LETTER, COUNT])
    met = Report(procedure="tautogram", satisfied=True, score=1.0, violations=[])
    for length in (None, SHORT):
        assert render_feedback(report, "en", length) == render_feedback(
            report, "en", length, "located"
        )
        assert render_composite_feedback([report, met], "en", length) == (
            render_composite_feedback([report, met], "en", length, "located")
        )
    assert render_transform_feedback(report, "en") == render_transform_feedback(
        report, "en", "located"
    )
    assert FEEDBACK_MODES[0] == "located"


def test_blind_is_one_text_for_every_suite_and_failure() -> None:
    report = _report([LETTER])
    satisfied = Report(procedure="lipogram", satisfied=True, score=1.0, violations=[])
    above = LengthVerdict(words=99, floor=50, ceiling=55, met=False)
    texts = {
        render_feedback(report, "en", None, "blind"),
        render_feedback(satisfied, "en", SHORT, "blind"),
        render_feedback(satisfied, "en", above, "blind"),
        render_transform_feedback(report, "en", "blind"),
        render_composite_feedback([report, satisfied], "en", SHORT, "blind"),
    }
    assert texts == {BLIND + "\n\n" + FENCE}
    assert is_feedback(BLIND + "\n\n" + FENCE)


def test_count_states_a_missed_window_as_its_rule_and_names_the_words_never() -> None:
    satisfied = Report(procedure="lipogram", satisfied=True, score=1.0, violations=[])
    short = render_feedback(satisfied, "en", SHORT, "count").splitlines()
    assert short[0] == "Your text meets the constraint but is too short. Revise it."
    assert short[2] == "- rule below_word_floor: 1 violation"
    above = LengthVerdict(words=99, floor=50, ceiling=55, met=False)
    long = render_feedback(satisfied, "en", above, "count").splitlines()
    assert long[0] == "Your text meets the constraint but is too long. Revise it."
    assert long[2] == "- rule above_word_ceiling: 1 violation"
    assert not any("99" in line or "75" in line for line in short[2:] + long[2:])
    assert is_feedback("\n".join(short)) and is_feedback("\n".join(long))


@pytest.mark.parametrize("rules", [1, MAX_FEEDBACK_VIOLATIONS, MAX_FEEDBACK_VIOLATIONS + 5])
def test_count_lines_are_capped_and_the_rest_counted(rules: int) -> None:
    report = _report([Violation(rule=f"r{i}", found="", expected="") for i in range(rules)] * 2)
    for text in (
        render_feedback(report, "en", None, "count"),
        render_transform_feedback(report, "en", "count"),
    ):
        listed = [line for line in text.splitlines() if line.startswith("- ")]
        assert listed == [
            f"- rule r{i}: 2 violations" for i in range(min(rules, MAX_FEEDBACK_VIOLATIONS))
        ]
        hidden = rules - len(listed)
        assert (f"... and {hidden} more" in text.splitlines()) == (hidden > 0)


# --- no count or blind text shows an offset, a found or an expected value, in any suite ------

#: Sentinels no checker or template produces.
SENTINEL = "QZXJ"


def _sanitised(report: Report) -> Report:
    """`report` with every violation's found, expected and offset replaced by sentinels."""
    violations = [
        v.model_copy(
            update={
                "found": f"{SENTINEL}found{i}",
                "expected": f"{SENTINEL}expected{i}",
                "offset": 987_650 + i,
            }
        )
        for i, v in enumerate(report.violations)
    ]
    return report.model_copy(update={"violations": violations})


def _render(record: InstanceRecord, mode: FeedbackMode, sanitise: bool) -> str:
    """The first repair prompt `record`'s first answer gets in `mode`, from its reports (each
    sanitised if asked) and length verdict."""
    reports = record.reports
    assert reports is not None
    if sanitise:
        reports = [_sanitised(r) for r in reports]
    if isinstance(record.instance, Composite):
        return render_composite_feedback(reports, "en", record.length, mode)
    if record.instance.suite == "transforms":
        return render_transform_feedback(reports[0], "en", mode)
    return render_feedback(reports[0], "en", record.length, mode)


def _leaks(text: str) -> bool:
    """Whether `text` shows a sentinel value or offset, or a located line's value phrases (a
    missed floor's or ceiling's word count among them)."""
    phrases = (SENTINEL, "98765", "at character", ", found ", ", expected ", ' words"')
    return any(phrase in text for phrase in phrases)


def _too_long(plan: Sequence[Task]) -> FakeModel:
    """Each length-ladder lipogram answered with its witness twice: above its ceiling."""
    answers = {}
    for task in plan:
        assert isinstance(task, Instance)
        text = lipogram_witness(task)
        answers[render_prompt(task)] = f"```\n{text} {text}\n```"
    return FakeModel(lambda p: answers.get(p, "```\nA plain little text.\n```"))


Fake = Callable[[Sequence[Task]], Model]

#: Every suite, with the fakes whose answers fail it in different ways.
SUITES: list[tuple[str, Callable[[], list[Row]], dict[str, Any], list[Fake]]] = [
    ("constraints-easy", lambda: mintable_pool("en")[0], {}, [golden_fake]),
    ("constraints-medium", lambda: mintable_pool("en")[0], {"level": "medium"}, [witness_fake]),
    ("composites", lambda: mintable_pool("en")[0], {"compose": 2}, [breaking_fake, golden_fake]),
    ("transforms", lambda: transform_rows("en")[0], {"suite": "transforms"}, [golden_fake]),
    (
        "lipograms",
        lambda: lipogram_rows("en")[0],
        {"suite": "lipograms"},
        [stray_letter_fake, golden_fake],
    ),
    (
        "lipograms-length",
        lambda: lipogram_rows("en", "length")[0],
        {"suite": "lipograms", "ladder": "length"},
        [_too_long, golden_fake],
    ),
    (
        "chronogram",
        lambda: chronogram_rows("en")[0],
        {"suite": "chronogram"},
        [overshoot_fake, golden_fake],
    ),
    (
        "vigilance",
        lambda: vigilance_rows("en")[0],
        {"suite": "vigilance"},
        [stray_letter_fake, golden_fake],
    ),
]


def _suite_run(
    rows: list[Row], options: dict[str, Any], fake: Fake, mode: FeedbackMode
) -> RunResult:
    suite: Suite = options.get("suite", "constraints")
    ladder: Ladder = options.get("ladder", "size")
    level = options.get("level", "easy")
    compose = options.get("compose", 1)
    limit = 6 if compose != 1 else None
    plan = plan_instances(
        rows, lang="en", seed=1, n=1, origin="minted", level=level, compose=compose,
        suite=suite, ladder=ladder,
    )  # fmt: skip
    return run(
        rows, fake(plan[:limit] if limit else plan), PARAMS, lang="en", seed=1, n=1,
        origin="minted", limit=limit, excluded=[], clock=lambda: CLOCK, repair_rounds=1,
        level=level, compose=compose, suite=suite, ladder=ladder, feedback=mode,
    )  # fmt: skip


@pytest.mark.parametrize("mode", ["count", "blind"])
@pytest.mark.parametrize(("name", "rows", "options", "fakes"), SUITES, ids=[s[0] for s in SUITES])
def test_count_and_blind_feedback_never_show_an_offset_or_a_value(
    name: str,
    rows: Callable[[], list[Row]],
    options: dict[str, Any],
    fakes: list[Fake],
    mode: FeedbackMode,
) -> None:
    """Every score repair a run sent equals the prompt rendered from its reports with every
    found, expected and offset replaced by a sentinel, and that prompt shows none of them: the
    text sent does not depend on any of them. The located prompt from the same sanitised
    reports does show them, so the check can fail."""
    valued = 0
    for fake in fakes:
        result = _suite_run(rows(), options, fake, mode)
        assert result.manifest.feedback_mode == mode
        for record in result.records:
            if not record.repairs or record.reports is None:
                continue
            sent = record.repairs[0].prompt
            assert sent == _render(record, mode, sanitise=True), (name, record.instance)
            assert not _leaks(sent), (name, sent)
            missed = record.length is not None and not record.length.met
            if missed or any(v.found or v.expected or v.offset is not None for r in record.reports
                             for v in r.violations):  # fmt: skip
                valued += 1
                assert _leaks(_render(record, "located", sanitise=True)), "red-proof"
    assert valued, f"{name}: no failed answer carried a value; the test checks nothing"


# --- the modes differ: a model that repairs only when told where -----------------------------


@pytest.mark.parametrize(
    ("suite", "rows"),
    [("lipograms", lambda: lipogram_rows("en")[0]), ("vigilance", lambda: vigilance_rows("en")[0])],
)
def test_a_model_that_needs_locations_repairs_only_under_located_feedback(
    suite: Suite, rows: Callable[[], list[Row]]
) -> None:
    plan = plan_instances(rows(), lang="en", seed=1, n=2, origin="minted", suite=suite)
    curves = {}
    for mode in FEEDBACK_MODES:
        result = run(
            rows(), locating_fake(plan), PARAMS, lang="en", seed=1, n=2, origin="minted",
            limit=None, excluded=[], clock=lambda: CLOCK, repair_rounds=2, suite=suite,
            feedback=mode,
        )  # fmt: skip
        curves[mode] = result.aggregates.repair_at_k
        assert result.manifest.feedback == mode
    assert curves == {"located": [0.0, 1.0, 1.0], "count": [0.0] * 3, "blind": [0.0] * 3}


# --- format repairs, the manifest, the run and the CLI ---------------------------------------


@pytest.mark.parametrize("mode", FEEDBACK_MODES)
def test_format_repairs_are_the_same_in_every_mode(mode: FeedbackMode) -> None:
    rows = lipogram_rows("en")[0]
    model = FakeModel(lambda p: "```\nnever closed")
    result = run(
        rows, model, PARAMS, lang="en", seed=1, n=1, origin="minted", limit=1, excluded=[],
        clock=lambda: CLOCK, repair_rounds=1, suite="lipograms", feedback=mode,
    )  # fmt: skip
    (record,) = result.records
    assert [a.prompt for a in record.repairs] == [render_format_feedback("ambiguous", "en")]
    assert record.repairs[0].prompt.startswith(_FORMAT_FEEDBACK["en"]["ambiguous"])


def test_a_located_run_records_no_mode_and_its_json_gains_no_key() -> None:
    rows = lipogram_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="lipograms")
    result = run(
        rows, stray_letter_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted",
        limit=None, excluded=[], clock=lambda: CLOCK, repair_rounds=1, suite="lipograms",
    )  # fmt: skip
    manifest = json.loads(result.manifest.model_dump_json())
    assert "feedback_mode" not in manifest and "feedback_mode_template_version" not in manifest
    assert result.manifest.feedback == "located"


@pytest.mark.parametrize("mode", ["count", "blind"])
def test_a_run_in_a_mode_records_it_and_its_version(mode: FeedbackMode) -> None:
    rows = lipogram_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="lipograms")
    result = run(
        rows, stray_letter_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted",
        limit=None, excluded=[], clock=lambda: CLOCK, repair_rounds=1, suite="lipograms",
        feedback=mode,
    )  # fmt: skip
    manifest = json.loads(result.manifest.model_dump_json())
    assert (manifest["feedback_mode"], manifest["feedback_mode_template_version"]) == (
        mode,
        FEEDBACK_MODE_TEMPLATE_VERSION,
    )
    loaded = RunResult.model_validate_json(result.model_dump_json())
    assert loaded.manifest.feedback == mode


def test_the_run_refuses_a_mode_without_repair_rounds_or_an_unknown_one() -> None:
    rows = lipogram_rows("en")[0]
    model = FakeModel(lambda p: "```\nx\n```")
    common: dict[str, Any] = dict(
        lang="en", seed=1, n=1, origin="minted", limit=1, excluded=[], suite="lipograms"
    )
    with pytest.raises(ValueError, match="needs repair rounds"):
        run(rows, model, PARAMS, feedback="count", **common)
    with pytest.raises(ValueError, match="feedback must be one of"):
        run(rows, model, PARAMS, repair_rounds=1, feedback="hidden", **common)  # type: ignore[arg-type]


def test_the_manifest_refuses_a_mode_without_its_version_or_without_rounds() -> None:
    rows = lipogram_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="lipograms")
    result = run(
        rows, stray_letter_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted",
        limit=None, excluded=[], clock=lambda: CLOCK, repair_rounds=1, suite="lipograms",
        feedback="count",
    )  # fmt: skip
    data = json.loads(result.manifest.model_dump_json())
    Manifest.model_validate(data)
    for change in (
        {"feedback_mode_template_version": None},
        {"feedback_mode": None},
        {"repair_rounds": 0, "feedback_template_version": None},
        {"feedback_mode": "located"},
    ):
        with pytest.raises(ValidationError):
            Manifest.model_validate({**data, **change})


def test_cli_runs_a_mode_and_names_it_in_the_summary(tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "lipograms", "--repair-rounds", "1"]
    result = CliRunner().invoke(app, [*args, "--feedback", "blind", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "feedback=blind repair@0=" in result.output
    assert RunResult.load(out).manifest.feedback_mode == "blind"
    located = CliRunner().invoke(app, [*args, "--out", str(tmp_path / "located.json")])
    assert located.exit_code == 0, located.output
    assert "feedback=located repair@0=" in located.output


@pytest.mark.parametrize(
    ("extra", "message"),
    [(["--feedback", "count"], "needs --repair-rounds"), (["--feedback", "hidden"], "one of")],
)
def test_cli_refuses_a_mode_without_rounds_or_an_unknown_mode(
    tmp_path: Path, extra: list[str], message: str
) -> None:
    out = tmp_path / "run.json"
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", *extra, "--out", str(out)])
    assert result.exit_code == 2
    assert message in result.output
    assert not out.exists()
