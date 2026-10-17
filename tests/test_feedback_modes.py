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
    misplaced_fake,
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
from denckring_bench.positions import positions_rows
from denckring_bench.prompts import (
    _FEEDBACK_MODES,
    _FENCE_INSTRUCTION,
    _FORMAT_FEEDBACK,
    COMPOSITE_TEMPLATE_VERSION,
    FEEDBACK_MODE_TEMPLATE_VERSION,
    FEEDBACK_MODES,
    FEEDBACK_TEMPLATE_VERSION,
    LIPOGRAM_LENGTH_TEMPLATE_VERSION,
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

REPORT = _report([LETTER, LETTER, COUNT], score=0.5)
SATISFIED = Report(procedure="lipogram", satisfied=True, score=1.0, violations=[])
ABOVE = LengthVerdict(words=99, floor=50, ceiling=55, met=False)
#: A transform report: one violation placed, two of one rule unplaced (ruling R73).
TRANSFORM = REPORT.model_copy(update={"violations": [LETTER, COUNT, COUNT]})


def _shapes(mode: FeedbackMode) -> dict[str, str]:
    """Every feedback shape in `mode`, the fence instruction left off: a single row with a
    missed floor, one above its ceiling (the length ladder), a composite, a transform."""
    texts = {
        "floor": render_feedback(REPORT, "en", SHORT, mode),
        "ceiling": render_feedback(SATISFIED, "en", ABOVE, mode),
        "composite": render_composite_feedback([SATISFIED, REPORT], "en", SHORT, mode),
        "transform": render_transform_feedback(TRANSFORM, "en", mode),
    }
    for text in texts.values():
        assert text.endswith("\n\n" + FENCE)
    return {shape: text.removesuffix("\n\n" + FENCE) for shape, text in texts.items()}


def test_located_text_is_pinned_to_its_versions_for_every_shape() -> None:
    """Ruling R113: `located` is every suite's feedback as it was, under its own versions; a
    change to its text fails here, so it cannot move silently with the modes."""
    assert (
        FEEDBACK_TEMPLATE_VERSION,
        LIPOGRAM_LENGTH_TEMPLATE_VERSION,
        COMPOSITE_TEMPLATE_VERSION,
        TRANSFORM_TEMPLATE_VERSION,
        _shapes("located"),
    ) == (
        "5",
        "1",
        "1",
        "5",
        {
            "floor": "A checker found that your text does not meet the constraint. Revise it.\n"
            "Score: 0.125 (1.000 means the constraint is met).\n"
            '- rule below_word_floor, found "75 words", expected "at least 300 words"\n'
            '- rule letter, found "e", expected "no \'e\'", at character 3 of your text, '
            "counting from 0\n"
            '- rule letter, found "e", expected "no \'e\'", at character 3 of your text, '
            "counting from 0\n"
            '- rule count, expected "14 lines"',
            "ceiling": "Your text meets the constraint but is too long. Revise it.\n"
            "Score: 0.556 (1.000 means the constraint is met).\n"
            '- rule above_word_ceiling, found "99 words", expected "at most 55 words"',
            "composite": "A checker found that your text does not meet every constraint. "
            "Revise it.\n"
            "Score: 0.125 (1.000 means every constraint is met).\n"
            '- rule below_word_floor, found "75 words", expected "at least 300 words"\n'
            "Constraint 1: met.\n"
            "Constraint 2: not met, score 0.500.\n"
            '- rule letter, found "e", expected "no \'e\'", at character 3 of your text, '
            "counting from 0\n"
            '- rule letter, found "e", expected "no \'e\'", at character 3 of your text, '
            "counting from 0\n"
            '- rule count, expected "14 lines"',
            "transform": "A checker found that your text does not follow the rule. Revise it.\n"
            "Score: 0.500 (1.000 means the rule is followed exactly).\n"
            "- rule letter, at character 3 of your text, counting from 0\n"
            "- rule count (2 times, no position given)",
        },
    ), (
        "located feedback changed: bump its version (FEEDBACK, LIPOGRAM_LENGTH, COMPOSITE or "
        "TRANSFORM_TEMPLATE_VERSION) and update this pin"
    )
    assert FEEDBACK_MODES[0] == "located"


def test_count_and_blind_text_is_pinned_to_its_version() -> None:
    # English's entry only: German has its own version (spec D18, R193).
    english = {"en": _FEEDBACK_MODES["en"]}
    assert (FEEDBACK_MODE_TEMPLATE_VERSION, english, _shapes("count")) == (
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
        {
            "floor": "A checker found that your text does not meet the constraint. Revise it.\n"
            "Score: 0.125 (1.000 means the constraint is met).\n"
            "- rule below_word_floor: 1 violation\n"
            "- rule count: 1 violation\n"
            "- rule letter: 2 violations",
            "ceiling": "Your text meets the constraint but is too long. Revise it.\n"
            "Score: 0.556 (1.000 means the constraint is met).\n"
            "- rule above_word_ceiling: 1 violation",
            "composite": "A checker found that your text does not meet every constraint. "
            "Revise it.\n"
            "Score: 0.125 (1.000 means every constraint is met).\n"
            "- rule below_word_floor: 1 violation\n"
            "Constraint 1: met.\n"
            "Constraint 2: not met, score 0.500.\n"
            "- rule count: 1 violation\n"
            "- rule letter: 2 violations",
            "transform": "A checker found that your text does not follow the rule. Revise it.\n"
            "Score: 0.500 (1.000 means the rule is followed exactly).\n"
            "- rule count: 2 violations\n"
            "- rule letter: 1 violation",
        },
    ), "count or blind feedback changed: bump FEEDBACK_MODE_TEMPLATE_VERSION and update this pin"
    assert set(_shapes("blind").values()) == {BLIND}


def test_count_reuses_the_located_lead_score_and_constraint_lines() -> None:
    """Spec D11 §4: `count` differs from `located` only in its violation lines. Its lead, score
    and a composite's constraint lines are located's, under located's versions (ruling R113)."""
    located, count = _shapes("located"), _shapes("count")

    def kept(text: str) -> list[str]:
        lines = text.split("\n")
        return lines[:2] + [line for line in lines[2:] if line.startswith("Constraint ")]

    for shape in located:
        assert kept(count[shape]) == kept(located[shape]), shape
        assert len(kept(count[shape])) >= 2
    assert [line for line in kept(count["composite"]) if line.startswith("Constraint")] == [
        "Constraint 1: met.",
        "Constraint 2: not met, score 0.500.",
    ]


def test_blind_is_one_text_for_every_suite_and_failure() -> None:
    report = _report([LETTER])
    texts = {
        render_feedback(report, "en", None, "blind"),
        render_feedback(SATISFIED, "en", SHORT, "blind"),
        render_feedback(SATISFIED, "en", ABOVE, "blind"),
        render_transform_feedback(report, "en", "blind"),
        render_composite_feedback([report, SATISFIED], "en", SHORT, "blind"),
    }
    assert texts == {BLIND + "\n\n" + FENCE}
    assert is_feedback(BLIND + "\n\n" + FENCE)


def test_count_states_a_missed_window_as_its_rule_and_names_the_words_never() -> None:
    short = render_feedback(SATISFIED, "en", SHORT, "count").splitlines()
    assert short[0] == "Your text meets the constraint but is too short. Revise it."
    assert short[2] == "- rule below_word_floor: 1 violation"
    long = render_feedback(SATISFIED, "en", ABOVE, "count").splitlines()
    assert long[0] == "Your text meets the constraint but is too long. Revise it."
    assert long[2] == "- rule above_word_ceiling: 1 violation"
    assert not any("99" in line or "75" in line for line in short[2:] + long[2:])
    assert is_feedback("\n".join(short)) and is_feedback("\n".join(long))


def test_count_lists_rules_sorted_whatever_order_they_fired_in() -> None:
    """Review M5: the order says nothing of where in the text a rule fired."""
    rules = ["zeta", "alpha", "mu", "alpha"]
    violations = [Violation(rule=r, found="", expected="") for r in rules]
    forward = render_feedback(_report(violations), "en", SHORT, "count")
    backward = render_feedback(_report(violations[::-1]), "en", SHORT, "count")
    assert forward == backward
    listed = [line.split(":")[0] for line in forward.splitlines() if line.startswith("- ")]
    assert listed == ["- rule below_word_floor", "- rule alpha", "- rule mu", "- rule zeta"]


@pytest.mark.parametrize("rules", [1, MAX_FEEDBACK_VIOLATIONS, MAX_FEEDBACK_VIOLATIONS + 5])
def test_count_lines_are_capped_and_the_rest_counted(rules: int) -> None:
    report = _report([Violation(rule=f"r{i}", found="", expected="") for i in range(rules)] * 2)
    for text in (
        render_feedback(report, "en", None, "count"),
        render_transform_feedback(report, "en", "count"),
    ):
        listed = [line for line in text.splitlines() if line.startswith("- ")]
        names = sorted(f"r{i}" for i in range(rules))[:MAX_FEEDBACK_VIOLATIONS]
        assert listed == [f"- rule {name}: 2 violations" for name in names]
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
    (
        "positions",
        lambda: positions_rows("en")[0],
        {"suite": "positions"},
        [misplaced_fake, golden_fake],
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


FORMAT_FAULTS = {"ambiguous": "```\nnever closed", "empty": "```\n\n```"}


def _format_chain(mode: FeedbackMode, status: str) -> list[str]:
    """The repair prompts of a two-round chain in `mode`: a first answer the checker fails, then
    answers with the format fault `status`, so the second round is a format repair."""
    rows = lipogram_rows("en")[0]
    fault = FORMAT_FAULTS[status]
    model = FakeModel(lambda p: fault if is_feedback(p) else "```\nA plain little text.\n```")
    result = run(
        rows, model, PARAMS, lang="en", seed=1, n=1, origin="minted", limit=1, excluded=[],
        clock=lambda: CLOCK, repair_rounds=2, suite="lipograms", feedback=mode,
    )  # fmt: skip
    (record,) = result.records
    assert record.repairs[1].extraction is not None
    assert record.repairs[1].extraction.status == status
    return [a.prompt for a in record.repairs]


@pytest.mark.parametrize("status", sorted(FORMAT_FAULTS))
def test_format_repairs_are_the_same_in_every_mode(status: str) -> None:
    """Review M3: a format repair after a score repair is the format message in every mode;
    only the score repair before it differs."""
    chains = {mode: _format_chain(mode, status) for mode in FEEDBACK_MODES}
    message = render_format_feedback("ambiguous" if status == "ambiguous" else "empty", "en")
    assert {chain[1] for chain in chains.values()} == {message}
    assert message.startswith(_FORMAT_FEEDBACK["en"][status])
    assert len({chain[0] for chain in chains.values()}) == len(FEEDBACK_MODES)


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
    assert "repair@0=" in located.output and "feedback=" not in located.output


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
