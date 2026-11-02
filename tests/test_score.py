"""Scoring outside answers (spec D19, R204): `score` grades an answers file against a frozen
file through the ordinary `run` path, one result per seed, always off-protocol."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from denckring_bench import answers, frozen
from denckring_bench.cli import app
from denckring_bench.fakes import witness_fake
from denckring_bench.manifest import Manifest, RunResult
from denckring_bench.models import (
    AnswersSource,
    Backend,
    ModelSetupError,
    OllamaInfo,
    SamplingParams,
    Turn,
)
from denckring_bench.pooling import fingerprint, instance_key
from denckring_bench.protocol import departures, load, versions
from denckring_bench.run import plan_instances, run, select_rows
from denckring_bench.vigilance import witness as vigilance_witness

LABEL = "vigilance"
CLOCK = datetime(2026, 11, 2, tzinfo=UTC)


@pytest.fixture(scope="module")
def items() -> list[frozen.FrozenItem]:
    """The frozen vigilance items of seed 1, as `freeze` writes them."""
    return frozen.build(LABEL, 1)


def _witness(item: frozen.FrozenItem) -> str:
    text = vigilance_witness(item.instance)
    assert text is not None, item.unit_key
    return f"```\n{text}\n```"


def _lines(pairs: list[tuple[str, str]]) -> bytes:
    rows = [json.dumps({"unit_key": key, "answer": answer}) for key, answer in pairs]
    return ("\n".join(rows) + "\n").encode("utf-8")


def _golden(items: list[frozen.FrozenItem]) -> bytes:
    return _lines([(item.unit_key, _witness(item)) for item in items])


def _write(tmp_path: Path, items: list[frozen.FrozenItem], data: bytes) -> tuple[Path, Path]:
    frozen_path, answers_path = tmp_path / f"{LABEL}.jsonl", tmp_path / "answers.jsonl"
    frozen_path.write_text("".join(frozen.dump_line(i) for i in items), encoding="utf-8")
    answers_path.write_bytes(data)
    return frozen_path, answers_path


def _score(tmp_path: Path, items: list[frozen.FrozenItem], data: bytes) -> tuple[int, str, Path]:
    frozen_path, answers_path = _write(tmp_path, items, data)
    out = tmp_path / "scored"
    result = CliRunner().invoke(
        app,
        [
            "score", str(frozen_path), str(answers_path),
            "--model-id", "outside-model", "--out-dir", str(out),
        ],
    )  # fmt: skip
    return result.exit_code, result.output, out


def test_witness_answers_all_pass_in_an_ordinary_result(
    tmp_path: Path, items: list[frozen.FrozenItem]
) -> None:
    data = _golden(items)
    code, output, out = _score(tmp_path, items, data)
    assert code == 0, output
    assert sorted(p.name for p in out.iterdir()) == [f"{LABEL}-seed1.json"]
    result = RunResult.load(out / f"{LABEL}-seed1.json")
    assert [instance_key(r.instance) for r in result.records] == [i.unit_key for i in items]
    assert [r.prompt for r in result.records] == [i.prompt for i in items]
    assert all(r.error is None for r in result.records)
    assert result.aggregates.pass_at_1_strict == 1.0
    manifest = result.manifest
    assert manifest.model_id == "outside-model" and manifest.seed == 1
    assert manifest.backend == Backend(
        name="answers",
        answers=AnswersSource(
            sha256=hashlib.sha256(data).hexdigest(), frozen_version=frozen.FROZEN_VERSION
        ),
    )


def test_report_reads_the_result_and_calls_it_off_protocol(
    tmp_path: Path, items: list[frozen.FrozenItem]
) -> None:
    code, output, out = _score(tmp_path, items, _golden(items))
    assert code == 0, output
    shown = CliRunner().invoke(app, ["report", str(out / f"{LABEL}-seed1.json")])
    assert shown.exit_code == 0, shown.output
    assert "answers scored from outside" in shown.output


def test_an_answers_result_departs_from_every_protocol(
    tmp_path: Path, items: list[frozen.FrozenItem]
) -> None:
    result = answers.score(items, _golden(items), "outside-model", clock=lambda: CLOCK)[1]
    for version in versions():
        assert any("from outside" in d for d in departures(result.manifest, load(version)))


def test_the_answers_result_shares_the_suites_fingerprint_with_a_bench_run(
    items: list[frozen.FrozenItem],
) -> None:
    """Who answered is the model's side of the manifest: a scored result compares with a bench
    run of the same label and seed (`pooling.fingerprint`)."""
    scored = answers.score(items, _golden(items), "outside-model", clock=lambda: CLOCK)[1]
    args = frozen.FROZEN_SUITES[LABEL]
    rows, excluded = select_rows(args.suite, args.lang, args.ladder, args.level)
    plan = plan_instances(
        rows, lang=args.lang, seed=1, n=args.n, origin="minted", level=args.level,
        suite=args.suite, ladder=args.ladder,
    )  # fmt: skip
    native = run(
        rows, witness_fake(plan), SamplingParams(max_tokens=64), lang=args.lang, seed=1,
        n=args.n, origin="minted", limit=None, excluded=excluded, clock=lambda: CLOCK,
        level=args.level, suite=args.suite, ladder=args.ladder,
    )  # fmt: skip
    assert fingerprint(scored.manifest) == fingerprint(native.manifest)


def test_a_missing_answer_is_that_units_error(
    tmp_path: Path, items: list[frozen.FrozenItem]
) -> None:
    missing = items[3].unit_key
    data = _lines([(i.unit_key, _witness(i)) for i in items if i.unit_key != missing])
    code, output, out = _score(tmp_path, items, data)
    assert code == 0, output
    result = RunResult.load(out / f"{LABEL}-seed1.json")
    errors = {instance_key(r.instance): r.error for r in result.records if r.error is not None}
    assert errors == {missing: f"ModelCallError: no answer for unit {missing}"}
    assert len(result.records) == len(items)


def test_units_with_one_prompt_get_their_own_answers(items: list[frozen.FrozenItem]) -> None:
    """Instances that differ only in their mint seed render one prompt under two keys; each is
    answered by its own key, never by its prompt."""
    by_prompt: dict[str, list[str]] = {}
    for item in items:
        by_prompt.setdefault(item.prompt, []).append(item.unit_key)
    first, second = next(keys for keys in by_prompt.values() if len(set(keys)) > 1)[:2]
    data = _lines([(i.unit_key, _witness(i)) for i in items if i.unit_key != second])
    result = answers.score(items, data, "outside-model", clock=lambda: CLOCK)[1]
    errors = {instance_key(r.instance) for r in result.records if r.error is not None}
    assert errors == {second}
    assert first not in errors


def test_a_frozen_file_that_is_not_the_plan_is_refused(
    tmp_path: Path, items: list[frozen.FrozenItem]
) -> None:
    swapped = [items[1], items[0], *items[2:]]
    code, output, out = _score(tmp_path, swapped, _golden(items))
    assert code == 2
    assert "not the plan this bench mints" in output
    assert not out.exists()


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda i: _lines([(i[0].unit_key, "a"), (i[0].unit_key, "b")]), "is repeated"),
        (lambda i: _lines([("0" * 16, "a")]), "is not in the frozen file"),
        (lambda i: b'{"unit_key": "x"}\n', "answers line 1 is not"),
        (lambda i: b"not json\n", "answers line 1 is not"),
        (lambda i: _lines([(i[0].unit_key, "a")]) + b'{"unit_key": 1, "answer": "b"}\n', "line 2"),
    ],
    ids=["duplicate", "unknown", "missing-field", "not-json", "wrong-type"],
)
def test_a_bad_answers_file_is_refused(
    tmp_path: Path, items: list[frozen.FrozenItem], make: object, message: str
) -> None:
    assert callable(make)
    code, output, out = _score(tmp_path, items, make(items))
    assert code == 2
    assert message in output
    assert not out.exists()


def test_an_existing_out_dir_is_refused(tmp_path: Path, items: list[frozen.FrozenItem]) -> None:
    (tmp_path / "scored").mkdir()
    code, output, _ = _score(tmp_path, items, _golden(items))
    assert code == 2
    assert "exists" in output
    assert list((tmp_path / "scored").iterdir()) == []


def _model(items: list[frozen.FrozenItem]) -> answers.AnswersModel:
    source = AnswersSource(sha256="0" * 64, frozen_version=frozen.FROZEN_VERSION)
    return answers.AnswersModel("m", {i.unit_key: "x" for i in items}, items, source)


def test_the_answers_model_refuses_a_repair_turn(items: list[frozen.FrozenItem]) -> None:
    model = _model(items)
    params = SamplingParams()
    turn = model.converse((), items[0].prompt, params=params)
    with pytest.raises(ModelSetupError, match="single-turn"):
        model.converse((turn,), "Try again.", params=params)


def test_the_answers_model_refuses_a_prompt_other_than_the_frozen_one(
    items: list[frozen.FrozenItem],
) -> None:
    model = _model(items)
    with pytest.raises(ModelSetupError, match="other than its frozen one"):
        model.converse((), items[0].prompt + " ", params=SamplingParams())
    assert isinstance(model.converse((), items[1].prompt, params=SamplingParams()), Turn)


def test_backend_answers_and_its_source_go_together() -> None:
    source = AnswersSource(sha256="0" * 64, frozen_version="1")
    with pytest.raises(ValueError, match="go together"):
        Backend(name="answers")
    with pytest.raises(ValueError, match="go together"):
        Backend(name="fake", answers=source)


#: A manifest as the bench wrote it before `score`: an Ollama backend, every optional field it
#: had then. Loading it and writing it back must give the same JSON, so its fingerprint and every
#: stored result's bytes stay as they were.
EXISTING_BACKEND = {
    "name": "ollama",
    "seeded": True,
    "ollama": OllamaInfo(
        url="http://localhost:11434", server_version="0.12.0", model="gpt-oss:20b",
        digest="abc", family="gptoss", parameter_size="20.9B", quantization_level="MXFP4",
        context_length=131072, capabilities=["completion", "thinking"], think="high",
        num_ctx=40000,
    ).model_dump(mode="json"),
    "reasoning_sent": "think=high",
}  # fmt: skip


#: A result written before `score` (`tests/data`), and the fingerprint `test_pooling` pins for it.
PRE_REPAIR = Path(__file__).parent / "data" / "pre-repair-result.json"
OLD_FINGERPRINT = "11f99d577da3cefe"


def test_an_existing_manifest_writes_back_unchanged() -> None:
    data = RunResult.load(PRE_REPAIR).manifest.model_dump(mode="json")
    data["backend"] = EXISTING_BACKEND
    text = json.dumps(data, sort_keys=True)
    loaded = Manifest.model_validate_json(text)
    assert json.dumps(loaded.model_dump(mode="json"), sort_keys=True) == text
    assert fingerprint(loaded) == OLD_FINGERPRINT


def test_a_line_separator_inside_an_answer_is_not_a_line_break(
    items: list[frozen.FrozenItem],
) -> None:
    answer = "one two three\u0085four"
    row = json.dumps({"unit_key": items[0].unit_key, "answer": answer}, ensure_ascii=False)
    found = answers.load_answers((row + "\n").encode("utf-8"), {items[0].unit_key})
    assert found == {items[0].unit_key: answer}


def test_a_frozen_file_that_is_not_utf8_is_refused(
    tmp_path: Path, items: list[frozen.FrozenItem]
) -> None:
    frozen_path, answers_path = _write(tmp_path, items, _golden(items))
    frozen_path.write_bytes(b'\xff\xfe{"unit_key": "x"}\n')
    out = tmp_path / "scored"
    result = CliRunner().invoke(
        app,
        ["score", str(frozen_path), str(answers_path), "--model-id", "m", "--out-dir", str(out)],
    )
    assert result.exit_code == 2
    assert "is not a frozen file" in result.output
    assert not out.exists()
