"""The transform suite (spec D9): source texts, minting, the apply proof, templates and their
guards (ruling R62), the prompt, the run and the result. No network, `--fake` only."""

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from denckring import check
from denckring.core.registry import get
from denckring.lang import get_pack
from test_templates import template_examples
from typer.testing import CliRunner

from denckring_bench import transforms as transforms_module
from denckring_bench.cli import app
from denckring_bench.composition import Task
from denckring_bench.fakes import PLACEHOLDER, apply_fake, golden_fake
from denckring_bench.levels import LEVELS, Level
from denckring_bench.manifest import Manifest, RunResult
from denckring_bench.mint import Instance, Unmintable, _placeholder_schemas, mint, mintable_pool
from denckring_bench.models import FakeModel, SamplingParams
from denckring_bench.prompts import (
    _FENCE_INSTRUCTION,
    _SOURCE_LABEL,
    FEEDBACK_TEMPLATE_VERSION,
    TRANSFORM_TEMPLATE_VERSION,
    is_feedback,
    render_prompt,
)
from denckring_bench.run import plan_instances, run
from denckring_bench.templates import (
    data_dir,
    omissions,
    placeholders,
    render_hint,
    transform_templates,
)
from denckring_bench.tiers import Row
from denckring_bench.transforms import (
    CHANNEL,
    DICTIONARY_SIZE,
    FIXED_PARAMS,
    INT_RANGES,
    LINE_WORDS,
    SOURCE_WORDS,
    TRANSFORM_ROWS,
    TransformMismatch,
    answer,
    dictionary_nouns,
    drawing_constants,
    mint_transform,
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
    nouns = set(get_pack("en").nouns())
    for seed in range(20):
        params = mint_transform("n_plus_7", "en", seed, level).params
        dictionary = params["dictionary"]
        low, high = DICTIONARY_SIZE
        assert low <= len(dictionary) <= high
        assert dictionary == sorted(set(dictionary)), "sorted, no repeats"
        assert set(dictionary) <= nouns & set(dictionary_nouns("en"))
        assert params["ambiguous_nouns"] == "strict"
        for line in params["source"].split("\n"):
            assert any(word in dictionary for word in _words(line)), "every line has a noun"
        assert any(word not in dictionary for word in _words(params["source"]))


def test_fixed_parameters_are_n_plus_7s_strict_reading() -> None:
    assert FIXED_PARAMS == {"n_plus_7": {"ambiguous_nouns": "strict"}}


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
            _placeholder_schemas(pid, "en", "constraints")
        assert raised.value.param == "source"
        names, _ = _placeholder_schemas(pid, "en", "transforms")
        assert "source" not in names
    assert frozenset({"source"}) == CHANNEL


def test_a_required_parameter_a_transform_template_omits_is_still_unmintable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The channel exempts `source` alone: slenderizing's `deleted` is required too."""
    _placeholder_schemas.cache_clear()
    bare = {**transform_templates("en"), "slenderizing": "Copy the source text."}
    monkeypatch.setattr("denckring_bench.templates.transform_templates", lambda lang: bare)
    try:
        with pytest.raises(Unmintable) as raised:
            _placeholder_schemas("slenderizing", "en", "transforms")
        assert raised.value.param == "deleted"
    finally:
        _placeholder_schemas.cache_clear()


@pytest.mark.parametrize("pid", ROWS)
def test_an_instance_defines_exactly_its_placeholders_plus_channel_and_fixed(pid: str) -> None:
    names, _ = _placeholder_schemas(pid, "en", "transforms")
    params = mint_transform(pid, "en", 0).params
    assert set(params) == set(names) | CHANNEL | set(FIXED_PARAMS.get(pid, {}))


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
    return sorted(properties - stated - set(listed.house) - set(listed.rows.get(pid, {})))


@pytest.mark.parametrize("pid", ROWS)
def test_every_transform_parameter_is_stated_or_listed_as_omitted(pid: str) -> None:
    assert not _unexplained(pid, TEMPLATES[pid]), pid


def test_the_omission_guard_names_a_parameter_a_template_drops() -> None:
    """Red-proof: n_plus_7's `offset` has no omission, so a template without it fails."""
    assert _unexplained("n_plus_7", "Replace the words.") == ["offset"]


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
    """The version covers the wrapper's source label, the template file and the drawing
    constants (rows, source lengths, ranges, dictionary size): a change forces a bump."""
    assert (TRANSFORM_TEMPLATE_VERSION, _SOURCE_LABEL, _transform_digest()) == (
        "1",
        {"en": "Source text:"},
        "fc2886c6313609df92c3be4726951491b2841756ba237117461954afb1e1a3aa",
    ), "transform text or draws changed: bump TRANSFORM_TEMPLATE_VERSION and update this pin"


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


def test_a_transform_repair_is_the_single_row_feedback() -> None:
    result = _run(golden_fake, "easy", repair_rounds=1)
    assert result.manifest.feedback_template_version == FEEDBACK_TEMPLATE_VERSION
    for record in result.records:
        (repair,) = record.repairs
        assert is_feedback(repair.prompt) and repair.prompt.endswith(FENCE)
        assert repair.report is not None, "the placeholder is graded against the source"
    assert result.aggregates.repair_at_k == [0.0, 0.0]


def test_a_constraints_run_has_no_by_row_and_no_suite() -> None:
    rows = mintable_pool("en")[0][:3]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted")
    result = run(
        rows, golden_fake(plan), PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
        excluded=[], clock=lambda: CLOCK,
    )  # fmt: skip
    data = json.loads(result.model_dump_json())
    assert "suite" not in data["manifest"] and "transform_template_version" not in data["manifest"]
    assert "by_row" not in data["aggregates"]
    assert all("suite" not in r["instance"] for r in data["records"])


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
