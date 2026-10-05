"""The transform suite (spec D9): source texts, minting, the apply proof, templates and their
guards (ruling R62), the prompt, the run and the result. No network, `--fake` only."""

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import versioned_snapshot
from denckring import Report, check, get, get_pack
from test_templates import template_examples
from typer.testing import CliRunner

import denckring_bench.cli as cli_module
import denckring_bench.run as run_module
from denckring_bench import transforms as transforms_module
from denckring_bench.cli import app
from denckring_bench.composition import Task
from denckring_bench.fakes import PLACEHOLDER, apply_fake, golden_fake
from denckring_bench.levels import LEVELS, Level
from denckring_bench.manifest import Manifest, RunResult
from denckring_bench.mint import Instance, Unmintable, mint, mintable_pool, placeholder_schemas
from denckring_bench.models import FakeModel, SamplingParams
from denckring_bench.prompts import (
    _FENCE_INSTRUCTION,
    _SOURCE_LABEL,
    _TRANSFORM_FEEDBACK,
    FEEDBACK_TEMPLATE_VERSION,
    TRANSFORM_TEMPLATE_VERSION,
    is_feedback,
    render_feedback,
    render_prompt,
    render_transform_feedback,
)
from denckring_bench.run import plan_instances, run
from denckring_bench.templates import (
    data_dir,
    omissions,
    parse_omissions,
    placeholders,
    render_hint,
    transform_templates,
)
from denckring_bench.tiers import Row
from denckring_bench.transforms import (
    CHANNEL,
    DICTIONARY_SIZE,
    DICTIONARY_WORDS_PER_LINE,
    INT_RANGES,
    LINE_WORDS,
    SOURCE_WORDS,
    TRANSFORM_ROWS,
    TransformMismatch,
    answer,
    dictionary_nouns,
    drawing_constants,
    graded_text,
    mint_transform,
    raw_text_offset,
    source_vocabulary,
    transform_rows,
)

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 1, tzinfo=UTC)

#: Seeds per level the apply proof and the copy test run over (the brief's 60).
PROOF_SEEDS = range(60)
#: Seeds per level the example-leak guard judges each template against.
GUARD_SEEDS = range(5)

ROWS = list(TRANSFORM_ROWS)


def _words(text: str) -> list[str]:
    return text.split()


# --- the source -----------------------------------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("pid", ROWS)
def test_a_source_is_lines_of_eight_everyday_words_of_the_levels_length(
    pid: str, level: Level
) -> None:
    vocabulary = set(source_vocabulary("en"))
    for seed in range(3):
        source = mint_transform(pid, "en", seed, level).params["source"]
        lines = source.split("\n")
        assert len(_words(source)) == SOURCE_WORDS[level]
        assert all(len(_words(line)) == LINE_WORDS for line in lines[:-1])
        assert 1 <= len(_words(lines[-1])) <= LINE_WORDS
        assert all(line == " ".join(_words(line)) for line in lines), "single spaces, no edges"
        assert set(_words(source)) <= vocabulary


def test_source_lengths_grow_with_the_level() -> None:
    assert [SOURCE_WORDS[level] for level in LEVELS] == [40, 120, 300]


@pytest.mark.parametrize("pid", ROWS)
def test_minting_is_seeded_per_row_and_level(pid: str) -> None:
    assert mint_transform(pid, "en", 3, "easy") == mint_transform(pid, "en", 3, "easy")
    assert mint_transform(pid, "en", 3, "easy") != mint_transform(pid, "en", 4, "easy")
    medium = mint_transform(pid, "en", 3, "medium")
    assert medium.params["source"] != mint_transform(pid, "en", 3, "hard").params["source"]
    assert (medium.level, medium.word_floor, medium.suite) == ("medium", None, "transforms")


def test_rows_draw_independently_of_each_other() -> None:
    sources = {mint_transform(pid, "en", 1, "easy").params["source"] for pid in ROWS}
    assert len(sources) == len(ROWS)


# --- the proof: apply passes, a copy fails ---------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("pid", ROWS)
def test_apply_passes_and_a_copied_source_fails_at_every_seed(pid: str, level: Level) -> None:
    for seed in PROOF_SEEDS:
        instance = mint_transform(pid, "en", seed, level)
        params = instance.params
        assert check(pid, answer(instance), lang="en", **params).satisfied, (pid, level, seed)
        copied = check(pid, params["source"], lang="en", **params)
        assert not copied.satisfied, f"{pid} {level} seed {seed}: a copy of the source passes"


def test_a_mismatch_at_minting_is_an_error_never_a_redraw(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def wrong(pid: str, text: str, **params: Any) -> str:
        calls.append(pid)
        return text  # the copy, which fails every row's checker

    monkeypatch.setattr(transforms_module, "apply", wrong)
    with pytest.raises(TransformMismatch):
        mint_transform("every_nth_word", "en", 1)
    assert calls == ["every_nth_word"], "one proof attempt, no redraw"


# --- per-row draws ---------------------------------------------------------------------------


def test_every_integer_range_lies_inside_its_schema() -> None:
    for (pid, name), (low, high) in INT_RANGES.items():
        schema = get(pid).params_schema()["properties"][name]
        assert low <= high
        assert schema.get("minimum", low) <= low
        assert high <= schema.get("maximum", high)


@pytest.mark.parametrize("level", LEVELS)
def test_drawn_integers_stay_in_range(level: Level) -> None:
    for (pid, name), (low, high) in INT_RANGES.items():
        values = {mint_transform(pid, "en", seed, level).params[name] for seed in range(40)}
        assert values <= set(range(low, high + 1)) and len(values) > 1


@pytest.mark.parametrize("level", LEVELS)
def test_a_slenderizing_letter_occurs_in_its_source(level: Level) -> None:
    for seed in range(20):
        params = mint_transform("slenderizing", "en", seed, level).params
        assert params["deleted"] in params["source"]


@pytest.mark.parametrize("level", LEVELS)
def test_n_plus_7_prints_a_dictionary_its_source_draws_nouns_from(level: Level) -> None:
    """Spec D9: every printed entry is a noun, every noun in the source is printed, and each
    line holds its dictionary words; the other words are no nouns at all."""
    nouns = set(get_pack("en").nouns())
    for seed in PROOF_SEEDS:
        params = mint_transform("n_plus_7", "en", seed, level).params
        dictionary = params["dictionary"]
        low, high = DICTIONARY_SIZE
        assert low <= len(dictionary) <= high
        assert dictionary == sorted(set(dictionary)), "sorted, no repeats"
        assert set(dictionary) <= nouns & set(dictionary_nouns("en")), "every entry a noun"
        source_nouns = {w for w in _words(params["source"]) if w in nouns}
        assert source_nouns <= set(dictionary), f"{level} {seed}: unprinted nouns"
        for line in params["source"].split("\n"):
            listed = [w for w in _words(line) if w in dictionary]
            assert len(listed) == min(DICTIONARY_WORDS_PER_LINE, len(_words(line)))
        assert any(word not in dictionary for word in _words(params["source"]))


def test_a_slenderizing_letter_is_drawn_by_its_occurrences() -> None:
    """A letter is drawn in proportion to how often its source holds it, so a near-copy (a
    letter that occurs once or twice) is rare: uniform over distinct letters gave 16.5%."""
    rare = 0
    seeds = range(200)
    for seed in seeds:
        params = mint_transform("slenderizing", "en", seed, "easy").params
        rare += params["source"].count(params["deleted"]) <= 2
    assert rare / len(seeds) < 0.05


@pytest.mark.parametrize("level", LEVELS)
def test_n_plus_7_reads_its_printed_dictionary_strictly_by_default(level: Level) -> None:
    """The bench sets no reading (denckring 0.4.0, ADR 0055): with the printed dictionary
    supplied, one listed word left unchanged fails, and a copy of the source fails as such."""
    for seed in range(5):
        instance = mint_transform("n_plus_7", "en", seed, level)
        assert "ambiguous_nouns" not in instance.params
        right, source = answer(instance).split(" "), instance.params["source"].split(" ")
        kept = next(i for i, word in enumerate(source) if word in instance.params["dictionary"])
        one_unchanged = " ".join(right[:kept] + [source[kept]] + right[kept + 1 :])
        rules = {v.rule for v in check("n_plus_7", one_unchanged, **instance.params).violations}
        assert rules == {"ambiguous_noun_unchanged"}, (level, seed, rules)
        copy = check("n_plus_7", instance.params["source"], **instance.params)
        assert "unchanged" in {v.rule for v in copy.violations}


# --- rows and exclusions ---------------------------------------------------------------------


def test_the_suite_is_the_six_rows_of_spec_d9() -> None:
    assert set(TRANSFORM_ROWS) == {
        "slenderizing", "boustrophedon", "every_nth_word", "column_reading", "haikuization",
        "n_plus_7",
    }  # fmt: skip
    rows, excluded = transform_rows("en")
    assert [r.procedure_id for r in rows] == sorted(TRANSFORM_ROWS)
    assert not excluded
    assert all(not r.external_proof for r in rows), "the proof is apply, per instance"


def test_a_language_without_transform_templates_has_no_rows() -> None:
    rows, excluded = transform_rows("de")
    assert not rows and {e.procedure_id for e in excluded} == set(TRANSFORM_ROWS)


def test_transform_rows_stay_out_of_the_constraints_pool() -> None:
    rows, excluded = mintable_pool("en")
    assert not {r.procedure_id for r in rows} & set(TRANSFORM_ROWS)
    reasons = {e.procedure_id: e.reason for e in excluded}
    assert all(reasons[pid].startswith("unmintable: source") for pid in TRANSFORM_ROWS)


# --- minting through the template (the channel parameter) ------------------------------------


def test_the_channel_parameter_is_mintable_only_in_the_transform_suite() -> None:
    for pid in TRANSFORM_ROWS:
        with pytest.raises(Unmintable) as raised:
            placeholder_schemas(pid, "en", "constraints")
        assert raised.value.param == "source"
        names, _ = placeholder_schemas(pid, "en", "transforms")
        assert "source" not in names
    assert frozenset({"source"}) == CHANNEL


def test_a_required_parameter_a_transform_template_omits_is_still_unmintable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The channel exempts `source` alone: slenderizing's `deleted` is required too."""
    placeholder_schemas.cache_clear()
    bare = {**transform_templates("en"), "slenderizing": "Copy the source text."}
    monkeypatch.setattr("denckring_bench.templates.transform_templates", lambda lang: bare)
    try:
        with pytest.raises(Unmintable) as raised:
            placeholder_schemas("slenderizing", "en", "transforms")
        assert raised.value.param == "deleted"
    finally:
        placeholder_schemas.cache_clear()


@pytest.mark.parametrize("pid", ROWS)
def test_an_instance_defines_exactly_its_placeholders_plus_channel(pid: str) -> None:
    names, _ = placeholder_schemas(pid, "en", "transforms")
    params = mint_transform(pid, "en", 0).params
    assert set(params) == set(names) | CHANNEL


# --- the instance ----------------------------------------------------------------------------


def test_a_constraints_instance_serialises_without_a_suite() -> None:
    instance = mint("lipogram", "en", 1)
    assert instance.suite is None and "suite" not in json.loads(instance.model_dump_json())
    transform = mint_transform("haikuization", "en", 1)
    assert json.loads(transform.model_dump_json())["suite"] == "transforms"
    assert Instance.model_validate_json(transform.model_dump_json()) == transform


@pytest.mark.parametrize(
    "change",
    [
        {"params": {}},
        {"params": {"source": 3}},
        {"origin": "fixture", "seed": None},
        {"level": "hard", "word_floor": 300},
    ],
)
def test_a_transform_instance_is_minted_with_a_source_and_no_floor(change: dict[str, Any]) -> None:
    good = mint_transform("haikuization", "en", 1, "easy").model_dump()
    Instance.model_validate(good)
    with pytest.raises(ValueError):
        Instance.model_validate({**good, **change})


# --- templates and their guards (spec D6, ruling R62) ----------------------------------------


TEMPLATES = dict(transform_templates("en"))


def test_every_suite_row_has_a_template_and_every_template_a_suite_row() -> None:
    assert set(TEMPLATES) == set(TRANSFORM_ROWS)


@pytest.mark.parametrize("pid", ROWS)
def test_every_transform_placeholder_names_a_parameter(pid: str) -> None:
    unknown = set(placeholders(TEMPLATES[pid])) - set(get(pid).params_schema()["properties"])
    assert not unknown, f"{pid}: placeholders {sorted(unknown)} name no parameter"


@pytest.mark.parametrize("pid", ROWS)
def test_no_transform_template_quotes_the_source(pid: str) -> None:
    """`source` is the channel: the wrapper shows it after the task, never the template."""
    assert not CHANNEL & set(placeholders(TEMPLATES[pid]))


def _unexplained(pid: str, text: str) -> list[str]:
    listed = omissions()
    properties = set(get(pid).params_schema()["properties"])
    stated = set(placeholders(text))
    # The transform templates' own omissions only: a per-row entry written for a constraints
    # hint says nothing about a transform template (review M3).
    return sorted(properties - stated - set(listed.house) - set(listed.transforms.get(pid, {})))


@pytest.mark.parametrize("pid", ROWS)
def test_every_transform_parameter_is_stated_or_listed_as_omitted(pid: str) -> None:
    assert not _unexplained(pid, TEMPLATES[pid]), pid


def test_the_omission_guard_names_a_parameter_a_template_drops() -> None:
    """Red-proof: a transform template without `{dictionary}` or `{offset}` fails, whatever the
    constraints hint's own omissions list for the row."""
    assert "dictionary" in omissions().rows["n_plus_7"]
    assert _unexplained("n_plus_7", "Replace the words.") == ["dictionary", "offset"]


def test_every_transform_omission_is_a_parameter_its_transform_template_leaves_unstated() -> None:
    for pid, params in omissions().transforms.items():
        assert pid in TEMPLATES, f"transform omissions for {pid}, which has no transform template"
        for name in params:
            assert name in get(pid).params_schema()["properties"], f"{pid}.{name}"
            assert name not in placeholders(TEMPLATES[pid]), f"{pid}.{name} is stated"


def test_the_omissions_file_reads_transform_tables() -> None:
    parsed = parse_omissions('[transforms.n_plus_7]\noffset = "why"\n', "f")
    assert parsed.transforms == {"n_plus_7": {"offset": "why"}}
    assert parse_omissions("", "f").transforms == {}


def test_source_is_a_listed_omission_with_its_reason() -> None:
    assert "source" in omissions().house


def _leaks(pid: str, text: str) -> list[tuple[Level, int, str]]:
    """Every example `text` offers that passes a minted instance's checker alone, judged on
    each instance's own source (ruling R62)."""
    found: list[tuple[Level, int, str]] = []
    for level in LEVELS:
        for seed in GUARD_SEEDS:
            params = mint_transform(pid, "en", seed, level).params
            for example in template_examples(text):
                if check(pid, example, lang="en", **params).satisfied:
                    found.append((level, seed, example))
    return found


@pytest.mark.parametrize("pid", ROWS)
def test_no_example_in_a_transform_template_is_a_passing_answer(pid: str) -> None:
    assert not _leaks(pid, TEMPLATES[pid])


def test_the_example_guard_catches_an_answer_quoted_in_a_template() -> None:
    """Red-proof: a template quoting an instance's own answer leaks it."""
    instance = mint_transform("haikuization", "en", 0, "easy")
    text = f'{TEMPLATES["haikuization"]} For instance "{answer(instance)}".'
    assert ("easy", 0, answer(instance)) in _leaks("haikuization", text)


# --- the prompt ------------------------------------------------------------------------------

FENCE = _FENCE_INSTRUCTION["en"]


@pytest.mark.parametrize("pid", ROWS)
def test_the_prompt_is_task_then_labelled_source_then_fence_instruction(pid: str) -> None:
    instance = mint_transform(pid, "en", 2, "medium")
    task = render_hint(pid, "en", instance.params, suite="transforms")
    source = instance.params["source"]
    assert render_prompt(instance) == (
        f"{task}\n\n{_SOURCE_LABEL['en']}\n```\n{source}\n```\n\n{FENCE}"
    )
    assert source not in task


def _transform_digest() -> str:
    path = data_dir().joinpath("transforms.en.toml")
    constants = json.dumps(drawing_constants(), sort_keys=True)
    return hashlib.sha256(path.read_bytes() + b"\0" + constants.encode()).hexdigest()


def test_transform_text_and_draws_are_pinned_to_their_version() -> None:
    """The version covers the wrapper's source label, the transform feedback text, the template
    file and the drawing constants (rows, source lengths, ranges, dictionary size): a change
    forces a bump. The drawing code is covered by the snapshot below."""
    assert (
        TRANSFORM_TEMPLATE_VERSION,
        _SOURCE_LABEL,
        _TRANSFORM_FEEDBACK,
        _transform_digest(),
    ) == (
        "5",
        {"en": "Source text:"},
        {
            "en": {
                "lead": "A checker found that your text does not follow the rule. Revise it.",
                "score": "Score: {score:.3f} (1.000 means the rule is followed exactly).",
                "rule": "- rule {rule}",
                "offset": ", at character {offset} of your text, counting from 0",
                "times": " ({count} times, no position given)",
                "more": "... and {count} more",
            }
        },
        "00f8b302775ae22f0f6cd42596fccae9be53e49941c6f9f31137e2b49b0c0b72",
    ), "transform text or draws changed: bump TRANSFORM_TEMPLATE_VERSION and update this pin"


@pytest.mark.parametrize("reader", ["source_vocabulary", "dictionary_nouns"])
def test_the_pinned_constants_cover_the_word_data(
    reader: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change in the upstream word data a source or an N+7 dictionary is drawn from changes the
    pinned constants, so the pin and the snapshot cue a version bump."""
    before = drawing_constants()
    words = getattr(transforms_module, reader)("en")
    monkeypatch.setattr(transforms_module, reader, lambda lang: words[1:])
    assert drawing_constants() != before


#: Every row at every level, seeds `SNAPSHOT_SEEDS`: each instance's JSON and its prompt, with
#: the text the pin above covers, as written at the version it records (review I2), with the
#: digest of each version's content in an append-only history (final review M2). Regenerate after
#: a deliberate change, with the version bumped first (`write_snapshot` refuses new content under
#: a recorded version): `uv run python -c "import test_transforms as t; t.write_snapshot()"` from
#: `tests/`.
SNAPSHOT = Path(__file__).parent / "data" / "transform-snapshot.json"
SNAPSHOT_SEEDS = (1, 2)


def _snapshot_versions() -> dict[str, str]:
    return {"transform_template_version": TRANSFORM_TEMPLATE_VERSION}


def _snapshot() -> dict[str, Any]:
    entries = [
        {"instance": json.loads(i.model_dump_json()), "prompt": render_prompt(i)}
        for pid in ROWS
        for level in LEVELS
        for seed in SNAPSHOT_SEEDS
        for i in [mint_transform(pid, "en", seed, level)]
    ]
    text = {
        "source_label": _SOURCE_LABEL,
        "feedback": _TRANSFORM_FEEDBACK,
        "templates_and_constants": _transform_digest(),
    }
    return {"text": text, "entries": entries}


def write_snapshot() -> None:
    versioned_snapshot.write(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_transform_instances_and_prompts_match_their_snapshot() -> None:
    """Any change to source generation, draw order, prompt layout, list rendering or the pinned
    text fails here until TRANSFORM_TEMPLATE_VERSION is bumped and the snapshot rewritten with
    it; a bump alone fails too."""
    versioned_snapshot.check(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_the_constraints_template_files_ignore_the_transform_file() -> None:
    """The transform templates live apart, so PROMPT_TEMPLATE_VERSION's pin does not move."""
    names = [f.name for f in data_dir().iterdir()]
    assert "transforms.en.toml" in names
    assert not any(n.startswith("prompts.") and "transform" in n for n in names)


# --- the run ---------------------------------------------------------------------------------


def _rows() -> list[Row]:
    return transform_rows("en")[0]


def _run(
    fake: Any, level: Level, *, repair_rounds: int = 0, n: int = 1, journal: Path | None = None
) -> RunResult:
    rows = _rows()
    plan: Sequence[Task] = plan_instances(
        rows, lang="en", seed=1, n=n, origin="minted", level=level, suite="transforms"
    )
    model: FakeModel = fake(plan)
    return run(
        rows, model, PARAMS, lang="en", seed=1, n=n, origin="minted", limit=None, excluded=[],
        clock=lambda: CLOCK, repair_rounds=repair_rounds, level=level, suite="transforms",
        journal=journal,
    )  # fmt: skip


@pytest.mark.parametrize("level", LEVELS)
def test_the_apply_fake_passes_every_transform(level: Level) -> None:
    result = _run(apply_fake, level, n=2)
    agg = result.aggregates
    assert agg.instances == 2 * len(ROWS)
    assert (agg.pass_at_1, agg.score_at_1, agg.pass_at_1_strict) == (1.0, 1.0, 1.0)
    assert agg.by_row is not None and set(agg.by_row) == set(TRANSFORM_ROWS)
    assert all(b.instances == 2 and b.pass_at_1 == 1.0 for b in agg.by_row.values())
    assert agg.composite is None
    assert all(isinstance(r.instance, Instance) for r in result.records)
    assert all(getattr(r.instance, "suite", None) == "transforms" for r in result.records)
    assert all(r.length is None and r.row_shape == "shaped" for r in result.records)
    proof = None if level == "easy" else "construction"
    assert all(r.level_proof == proof for r in result.records)


def test_a_transform_run_records_its_suite_and_version(tmp_path: Path) -> None:
    journal = tmp_path / "run.json.jsonl"
    result = _run(apply_fake, "hard", journal=journal)
    m = result.manifest
    assert (m.suite, m.transform_template_version) == ("transforms", TRANSFORM_TEMPLATE_VERSION)
    assert (m.compose, m.word_floor, m.level) == (None, None, "hard")
    assert m.word_source == transforms_module.word_source("en")
    assert RunResult.model_validate_json(result.model_dump_json()) == result
    lines = journal.read_text(encoding="utf-8").splitlines()
    assert Manifest.model_validate_json(lines[0]).suite == "transforms"


def test_a_transform_repair_is_the_transform_feedback() -> None:
    result = _run(golden_fake, "easy", repair_rounds=1)
    assert result.manifest.feedback_template_version == FEEDBACK_TEMPLATE_VERSION
    for record in result.records:
        (repair,) = record.repairs
        assert is_feedback(repair.prompt) and repair.prompt.endswith(FENCE)
        assert repair.prompt.startswith(_TRANSFORM_FEEDBACK["en"]["lead"] + "\n")
        assert repair.report is not None, "the placeholder is graded against the source"
    assert result.aggregates.repair_at_k == [0.0, 0.0]
    classes = result.aggregates.failure_classes
    assert "transcription" in classes and "unmapped" not in classes, classes


def _failing_answers(instance: Instance) -> list[str]:
    """Wrong answers of several kinds: unrelated text, the source copied, the answer missing
    its first word, the answer with its lines run together, a word inserted."""
    right = answer(instance)
    words = right.split()
    return [
        "A plain little text.",
        instance.params["source"],
        " ".join(words[1:]),
        " ".join(words),
        f"{words[0]} extra {' '.join(words[1:])}",
    ]


#: Every violation line a transform feedback may hold: a rule name and the checker's offset into
#: the model's own text, or a count; nothing a model could copy (ruling R73).
FEEDBACK_LINE = (
    r"- rule [a-z_]+"
    r"(, at character \d+ of your text, counting from 0| \(\d+ times, no position given\))?"
)


#: The fixed phrases of a transform feedback's violation lines; what is left is rule names.
_FIXED_PHRASES = re.compile(
    r", at character \d+ of your text, counting from 0| \(\d+ times, no position given\)"
    r"|^- rule |^\.\.\. and \d+ more$",
    re.MULTILINE,
)


def _leaked(report: Report, feedback: str) -> list[str]:
    """`expected` values of `report`'s violations that `feedback` shows outside its fixed text:
    the violation lines with their fixed phrases removed leave only rule names."""
    body = "\n".join(feedback.split("\n\n")[0].split("\n")[2:])
    left = _FIXED_PHRASES.sub(" ", body)
    tokens = set(re.findall(r"\w+", left))
    return [
        v.expected
        for v in report.violations
        if v.expected and (v.expected in tokens or (" " in v.expected and v.expected in left))
    ]


@pytest.mark.parametrize("pid", ROWS)
def test_transform_feedback_never_shows_the_answer(pid: str) -> None:
    lead, score = _TRANSFORM_FEEDBACK["en"]["lead"], "Score: "
    shown = 0
    for level in LEVELS:
        for seed in range(3):
            instance = mint_transform(pid, "en", seed, level)
            for text in _failing_answers(instance):
                report = check(pid, text, lang="en", **instance.params)
                if report.satisfied:
                    continue
                feedback = render_transform_feedback(report, "en")
                shown += any(v.expected for v in report.violations)
                assert not _leaked(report, feedback), (pid, level, seed)
                body = feedback.removesuffix("\n\n" + FENCE).split("\n")
                assert body[0] == lead and body[1].startswith(score)
                for line in body[2:]:
                    assert re.fullmatch(FEEDBACK_LINE, line) or re.fullmatch(
                        r"\.\.\. and \d+ more", line
                    ), line
    assert shown, "no failing answer carried an expected value: the test checks nothing"


def test_the_leak_check_catches_single_row_feedback() -> None:
    """Red-proof: the constraints renderer prints `expected`, which here is the answer."""
    instance = mint_transform("every_nth_word", "en", 1)
    words = answer(instance).split()
    report = check("every_nth_word", " ".join(words[1:]), lang="en", **instance.params)
    assert _leaked(report, render_feedback(report, "en"))
    assert not _leaked(report, render_transform_feedback(report, "en"))


# --- grading: each answer line stripped (ruling R74) ------------------------------------------


def test_graded_text_strips_each_line_and_nothing_else() -> None:
    assert graded_text("  a  b \n\tc\t\n\n d") == "a  b\nc\n\nd"


def test_edge_spaces_on_a_line_do_not_fail_a_transform() -> None:
    """The checker fails a boustrophedon line with a space at its edge; the transform suite
    grades each line stripped, and the record keeps the raw extraction."""
    rows = [r for r in transform_rows("en")[0] if r.procedure_id == "boustrophedon"]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="transforms")
    (instance,) = plan
    spaced = "\n".join(f" {line}  " for line in answer(instance).split("\n"))
    assert not check("boustrophedon", spaced, lang="en", **instance.params).satisfied
    model = FakeModel(lambda p: f"```\n{spaced}\n```", id="spaced")
    result = run(
        rows, model, PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None, excluded=[],
        clock=lambda: CLOCK, suite="transforms",
    )  # fmt: skip
    (record,) = result.records
    assert record.extraction is not None and record.extraction.text == spaced
    assert result.aggregates.pass_at_1 == 1.0


@pytest.mark.parametrize(
    ("raw", "graded_offset", "raw_offset"),
    [
        ("ab\ncd", 4, 4),
        ("  ab\n  cd", 0, 2),
        ("  ab\n  cd", 3, 7),
        ("  ab  \n\tcd", 2, 6),
        ("  ab  \n\tcd", 4, 9),
        ("  ab\n   \n  cd", 3, 8),
        ("  ab\n   \n  cd", 4, 11),
        ("  ab", 2, 4),
        ("  ab", 9, 4),
    ],
)
def test_an_offset_into_the_graded_text_maps_to_the_raw_extraction(
    raw: str, graded_offset: int, raw_offset: int
) -> None:
    graded = graded_text(raw)
    assert raw_text_offset(raw, graded_offset) == raw_offset
    if graded_offset < len(graded) and graded[graded_offset] != "\n":
        assert raw[raw_offset] == graded[graded_offset]


def test_transform_feedback_offsets_point_into_the_models_own_text() -> None:
    """Review M1: a model that indents inside the fence is shown offsets into its own text, not
    into the stripped text the checker saw."""
    rows = [r for r in transform_rows("en")[0] if r.procedure_id == "boustrophedon"]
    (instance,) = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="transforms")
    lines = answer(instance).split("\n")
    lines[1] = lines[0]  # line 2 copied forwards, not reversed
    indented = "\n".join(f"  {line}" for line in lines)
    graded = check("boustrophedon", graded_text(indented), lang="en", **instance.params)
    placed = [v.offset for v in graded.violations if v.offset is not None]
    assert placed, "the checker places no violation: the test checks nothing"
    model = FakeModel(lambda p: f"```\n{indented}\n```", id="indented")
    result = run(
        rows, model, PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None, excluded=[],
        clock=lambda: CLOCK, suite="transforms", repair_rounds=1,
    )  # fmt: skip
    (record,) = result.records
    feedback = record.repairs[0].prompt
    shown = [int(m) for m in re.findall(r"at character (\d+)", feedback)]
    assert shown == [raw_text_offset(indented, o) for o in placed][: len(shown)]
    assert shown[0] == placed[0] + 4  # two lines of two leading spaces each come before it
    assert record.report is not None  # the record keeps the checker's own offsets
    assert [v.offset for v in record.report.violations if v.offset is not None] == placed


def test_constraints_grading_does_not_strip_lines() -> None:
    """Only transforms strip: a constraints checker sees the extraction as it is."""
    rows = [r for r in mintable_pool("en")[0] if r.procedure_id == "lipogram"]
    seen: list[str] = []
    real = check

    def spy(pid: str, text: str, **kwargs: Any) -> Report:
        seen.append(text)
        return real(pid, text, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_module, "check", spy)
        run(
            rows, FakeModel(lambda p: "```\n  some text  \n```", id="x"), PARAMS, lang="en",
            seed=1, n=1, origin="minted", limit=None, excluded=[], clock=lambda: CLOCK,
        )  # fmt: skip
    assert "  some text  " in seen and "some text" not in seen


def test_a_constraints_run_has_no_by_row_and_no_suite() -> None:
    rows = mintable_pool("en")[0][:3]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted")
    result = run(
        rows, golden_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK,
    )  # fmt: skip
    data = json.loads(result.model_dump_json())
    assert "suite" not in data["manifest"] and "transform_template_version" not in data["manifest"]
    assert "by_row" not in data["aggregates"] and "pass_at_1_fenced" not in data["aggregates"]
    assert all("suite" not in r["instance"] for r in data["records"])


def _commenting_fake(plan: Sequence[Task]) -> FakeModel:
    """Every other instance answered right in a fence, the rest right but bare and with a line
    of commentary before it."""
    responses: dict[str, str] = {}
    for i, task in enumerate(plan):
        assert isinstance(task, Instance)
        text = answer(task)
        responses[render_prompt(task)] = (
            f"```\n{text}\n```" if i % 2 == 0 else f"Here is the rewritten text:\n{text}"
        )
    return FakeModel(lambda p: responses[p], id="commenting")


def test_transform_aggregates_report_pass_at_1_among_fenced_answers() -> None:
    """Ruling R75: every word counts in a transform, so a bare answer with commentary always
    fails for a reason that is not the skill; pass@1 among fenced answers sits beside the
    headline."""
    result = _run(_commenting_fake, "easy")
    agg = result.aggregates
    assert agg.extraction["fenced"] == 3 and agg.extraction["bare"] == 3
    assert agg.pass_at_1 == 0.5 and agg.pass_at_1_fenced == 1.0
    data = json.loads(result.model_dump_json())
    assert data["aggregates"]["pass_at_1_fenced"] == 1.0
    assert RunResult.model_validate(data).aggregates == agg


def test_the_transform_summary_prints_the_fenced_rate_and_the_top_rules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ruling R75 and review M9, on a run with failures: the rules, not the classes."""
    result = _run(_commenting_fake, "easy")
    cli_module._summary(result, tmp_path / "result.json")
    out = capsys.readouterr().out
    assert "pass@1 among fenced=1.000 (fenced=3 bare=3)" in out
    top = " ".join(f"{k}={n}" for k, n in list(result.aggregates.violation_rules.items())[:8])
    assert top and f"top rules: {top}" in out
    assert "failure classes" not in out and "pass@1 by shape" not in out


def test_a_transform_run_with_no_fenced_answer_has_no_fenced_rate() -> None:
    result = _run(lambda plan: FakeModel(lambda p: "no fence here", id="bare"), "easy")
    assert result.aggregates.pass_at_1_fenced is None
    assert "pass_at_1_fenced" not in json.loads(result.model_dump_json())["aggregates"]


def test_a_result_refuses_records_of_the_other_suite() -> None:
    result = _run(apply_fake, "easy")
    data = json.loads(result.model_dump_json())
    constraints_manifest = {
        k: v
        for k, v in data["manifest"].items()
        if k not in ("suite", "transform_template_version")
    }
    with pytest.raises(ValueError, match="suite"):
        RunResult.model_validate({**data, "manifest": constraints_manifest})
    rows = mintable_pool("en")[0][:1]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted")
    single = run(
        rows, golden_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK,
    )  # fmt: skip
    mixed = {**data, "records": json.loads(single.model_dump_json())["records"]}
    with pytest.raises(ValueError, match="suite"):
        RunResult.model_validate(mixed)


@pytest.mark.parametrize(
    "change",
    [
        {"suite": "transforms"},
        {"transform_template_version": "1"},
        {"suite": "transforms", "transform_template_version": "1", "compose": 2,
         "composition_version": "x", "composite_template_version": "1"},
    ],
)  # fmt: skip
def test_a_manifest_refuses_a_half_or_composed_suite(change: dict[str, Any]) -> None:
    manifest = _run(apply_fake, "easy").manifest.model_dump()
    clean = {k: v for k, v in manifest.items() if k not in ("suite", "transform_template_version")}
    Manifest.model_validate(clean)
    with pytest.raises(ValueError):
        Manifest.model_validate({**clean, **change})


def test_transforms_are_not_composed_nor_taken_from_fixtures() -> None:
    rows = _rows()
    with pytest.raises(ValueError):
        plan_instances(rows, lang="en", seed=1, n=1, origin="minted", compose=2, suite="transforms")
    with pytest.raises(ValueError):
        plan_instances(rows, lang="en", seed=1, n=1, origin="fixture", suite="transforms")


def test_the_apply_fake_gives_repairs_the_placeholder() -> None:
    plan = plan_instances(_rows(), lang="en", seed=1, n=1, origin="minted", suite="transforms")
    model = apply_fake(plan)
    first = plan[0]
    assert isinstance(first, Instance)
    assert answer(first) in model.complete(render_prompt(first), params=PARAMS).text
    feedback = "A checker found that your text does not meet the constraint. Revise it.\nx"
    assert model.complete(feedback, params=PARAMS).text == PLACEHOLDER


# --- the CLI ---------------------------------------------------------------------------------


@pytest.mark.parametrize("level", ["easy", "hard"])
def test_a_fake_transform_run_passes_and_says_so(tmp_path: Path, level: Level) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "transforms", "--level", level]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert f"suite=transforms level={level} source words={SOURCE_WORDS[level]}" in result.output
    assert "pass@1=1.000" in result.output and "pass@1 by row" in result.output
    assert "pass@1 among fenced=1.000 (fenced=" in result.output  # ruling R75
    # Review M9: shapes and classes say nothing for transforms; the rules do.
    assert "pass@1 by shape" not in result.output and "failure classes" not in result.output
    assert "top rules: none" in result.output
    loaded = RunResult.load(out)
    assert loaded.manifest.suite == "transforms"
    assert {r.instance.procedure_id for r in loaded.records} == set(TRANSFORM_ROWS)  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("extra", "hint"),
    [
        (["--compose", "2"], "--compose"),
        (["--fixture-params"], "--fixture-params"),
    ],
)
def test_transforms_with_compose_or_fixtures_is_a_usage_error(
    tmp_path: Path, extra: list[str], hint: str
) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "transforms", *extra, "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and hint in result.output and not out.exists()


def test_an_unknown_suite_is_a_usage_error() -> None:
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--suite", "poems"])
    assert result.exit_code == 2 and "--suite" in result.output


def test_a_fake_transform_run_takes_repair_rounds(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "transforms", "--repair-rounds", "1"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    loaded = RunResult.load(out)
    assert loaded.manifest.repair_rounds == 1 and loaded.aggregates.pass_at_1 == 1.0
