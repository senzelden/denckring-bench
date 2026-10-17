"""German runs (spec D18): what German refuses (R195), its labels (R194), and the five headline
suites end to end with the fake backend."""

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from denckring_bench import run as run_module
from denckring_bench.chronograms import constants as chronogram_constants
from denckring_bench.cli import app
from denckring_bench.headline import HeadlineSet
from denckring_bench.letters import letter_frequencies_version
from denckring_bench.lipograms import ladder_constants
from denckring_bench.manifest import RunResult
from denckring_bench.pooling import SUITE_LABELS, label_lang, label_of, pool, suite_label
from denckring_bench.prompts import (
    CHRONOGRAM_TEMPLATE_VERSIONS,
    LIPOGRAM_LENGTH_TEMPLATE_VERSIONS,
    LIPOGRAM_TEMPLATE_VERSIONS,
    PROMPT_LANGS,
    PROMPT_TEMPLATE_VERSIONS,
    VIGILANCE_TEMPLATE_VERSIONS,
)
from denckring_bench.run import LANGUAGE_NAMES, TEMPLATE_SUITES, language_refusal, select_rows
from denckring_bench.templates import SUITES
from denckring_bench.tiers import Exclusion
from denckring_bench.vigilance import constants as vigilance_constants


def _run(out: Path, *args: str) -> Any:
    return CliRunner().invoke(app, ["run", "--fake", "--seed", "1", "--out", str(out), *args])


# --- refusals (R195) ------------------------------------------------------------------------


@pytest.mark.parametrize("suite", ["transforms", "turns", "positions"])
def test_german_refuses_a_suite_without_german_templates(tmp_path: Path, suite: str) -> None:
    out = tmp_path / "r.json"
    result = _run(out, "--lang", "de", "--suite", suite)
    assert result.exit_code == 2, result.output
    assert f"no German templates for {suite}" in result.output
    assert not out.exists() and not out.with_name(out.name + ".jsonl").exists()


def test_german_refuses_composition(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    result = _run(out, "--lang", "de", "--compose", "2")
    assert result.exit_code == 2, result.output
    assert "no German templates for composition" in result.output
    assert not out.exists()


def test_a_live_german_refusal_comes_before_any_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No key in the environment and no fake: the refusal is the first thing said.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out = tmp_path / "r.json"
    result = CliRunner().invoke(
        app, ["run", "--seed", "1", "--lang", "de", "--suite", "turns", "--out", str(out)]
    )
    assert result.exit_code == 2 and "no German templates for turns" in result.output
    assert not out.exists()


def test_the_template_table_agrees_with_the_rows_each_language_selects() -> None:
    # A suite a language has templates for selects rows there; one it lacks selects none.
    assert set(TEMPLATE_SUITES) == set(PROMPT_LANGS) <= set(LANGUAGE_NAMES)
    for lang in PROMPT_LANGS:
        for suite in SUITES:
            rows, _ = select_rows(suite, lang, "size")
            assert bool(rows) == (suite in TEMPLATE_SUITES[lang]), (lang, suite)
            assert (language_refusal(suite, lang, 1) is None) == bool(rows), (lang, suite)
    assert language_refusal("constraints", "en", 2) is None
    assert language_refusal("constraints", "de", 2) == "no German templates for composition"


def test_a_run_with_no_rows_refuses_with_the_exclusion_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    excluded = [Exclusion(procedure_id="lipogram", reason="no_prompt_hint: no en prompt hint")]
    monkeypatch.setattr(run_module, "mintable_pool", lambda lang, level="easy": ([], excluded))
    out = tmp_path / "r.json"
    result = _run(out)
    assert result.exit_code == 2, result.output
    assert "no rows" in result.output
    assert "lipogram: no_prompt_hint: no en prompt hint" in result.output
    assert not out.exists()


# --- labels (R194) --------------------------------------------------------------------------


def test_labels_carry_a_non_english_language() -> None:
    assert label_of(None, "hard", None, None, "en") == "constraints-hard"
    assert label_of(None, "hard", None, None, "de") == "constraints-hard-de"
    assert label_of("lipograms", "easy", None, "size", "de") == "lipograms-de"
    assert label_of("lipograms", "easy", None, "length", "de") == "lipograms-length-de"
    assert label_of("chronogram", "easy", None, None, "de") == "chronogram-de"
    assert {"lipograms-de", "constraints-hard-de", "vigilance-de"} <= SUITE_LABELS
    assert label_lang("lipograms-length") == "en" and label_lang("constraints-hard") == "en"
    assert label_lang("lipograms-length-de") == "de" and label_lang("vigilance-de") == "de"


def test_an_english_and_a_german_run_never_pool(tmp_path: Path) -> None:
    en, de = tmp_path / "en.json", tmp_path / "de.json"
    assert _run(en, "--suite", "chronogram").exit_code == 0
    assert _run(de, "--suite", "chronogram", "--lang", "de").exit_code == 0
    runs = [RunResult.load(en), RunResult.load(de)]
    assert runs[0].manifest.model_id == runs[1].manifest.model_id
    pooled = pool(runs)
    assert sorted(p.label for p in pooled) == ["chronogram", "chronogram-de"]
    assert all(p.seeds == (1,) for p in pooled)
    report = CliRunner().invoke(app, ["report", str(en), str(de)])
    assert report.exit_code == 0, report.output
    assert "chronogram-de" in report.output


def test_a_headline_set_is_in_one_language() -> None:
    base: dict[str, Any] = {
        "version": "9",
        "provisional": False,
        "reference_models": ["a", "b"],
        "protocol": "1",
    }
    one = "0123456789abcdef"
    HeadlineSet.model_validate({**base, "suites": {"lipograms-de": one, "chronogram-de": one}})
    with pytest.raises(ValueError, match="one language"):
        HeadlineSet.model_validate({**base, "suites": {"lipograms": one, "chronogram-de": one}})


# --- the five German suites end to end --------------------------------------------------------


#: Each German version table, set to a sentinel of its own in the end-to-end runs, so a manifest
#: field that read the English entry (equal to German's today) or another table fails.
GERMAN_VERSIONS = {
    "prompt": PROMPT_TEMPLATE_VERSIONS,
    "lipogram": LIPOGRAM_TEMPLATE_VERSIONS,
    "lipogram_length": LIPOGRAM_LENGTH_TEMPLATE_VERSIONS,
    "chronogram": CHRONOGRAM_TEMPLATE_VERSIONS,
    "vigilance": VIGILANCE_TEMPLATE_VERSIONS,
}


@pytest.fixture(autouse=True)
def german_sentinels(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, versions in GERMAN_VERSIONS.items():
        monkeypatch.setitem(versions, "de", f"de-{name}-sentinel")


def _german(tmp_path: Path, *args: str) -> RunResult:
    out = tmp_path / "de.json"
    result = _run(out, "--lang", "de", "--n", "2", *args)
    assert result.exit_code == 0, result.output
    rescored = tmp_path / "rescored.json"
    again = CliRunner().invoke(app, ["rescore", str(out), "--out", str(rescored)])
    assert again.exit_code == 0, again.output
    assert "nothing moved" in again.output
    run = RunResult.load(out)
    m = run.manifest
    assert m.lang == "de" and m.seed == 1 and m.n == 2
    assert m.prompt_template_version == "de-prompt-sentinel"
    assert m.word_source is not None
    return run


def _german_letter_table(version: str | None) -> None:
    assert version == letter_frequencies_version("de")
    assert version != letter_frequencies_version("en")


@pytest.mark.parametrize("level", ["easy", "hard"])
def test_german_constraints(tmp_path: Path, level: str) -> None:
    m = _german(tmp_path, "--level", level).manifest
    assert m.suite is None and m.level == level
    assert suite_label(m) == f"constraints-{level}-de"


def test_german_lipograms(tmp_path: Path) -> None:
    m = _german(tmp_path, "--suite", "lipograms").manifest
    assert m.lipogram_template_version == "de-lipogram-sentinel"
    assert m.lipogram_constants == ladder_constants("size", "de")
    assert m.lipogram_constants != ladder_constants("size", "en")
    assert suite_label(m) == "lipograms-de"
    _german_letter_table(m.letter_frequencies_version)


def test_german_lipogram_length_ladder(tmp_path: Path) -> None:
    m = _german(tmp_path, "--suite", "lipograms", "--ladder", "length").manifest
    assert m.lipogram_template_version == "de-lipogram-sentinel"
    assert m.lipogram_length_template_version == "de-lipogram_length-sentinel"
    assert m.lipogram_constants == ladder_constants("length", "de")
    assert m.lipogram_constants != ladder_constants("length", "en")
    assert suite_label(m) == "lipograms-length-de"
    _german_letter_table(m.letter_frequencies_version)


def test_german_chronogram(tmp_path: Path) -> None:
    m = _german(tmp_path, "--suite", "chronogram").manifest
    assert m.chronogram_template_version == "de-chronogram-sentinel"
    assert m.chronogram_constants == chronogram_constants("de")
    assert m.chronogram_constants != chronogram_constants("en")
    assert suite_label(m) == "chronogram-de"


def test_german_vigilance(tmp_path: Path) -> None:
    m = _german(tmp_path, "--suite", "vigilance").manifest
    assert m.vigilance_template_version == "de-vigilance-sentinel"
    assert m.vigilance_constants == vigilance_constants("de")
    assert m.vigilance_constants != vigilance_constants("en")
    assert suite_label(m) == "vigilance-de"
    _german_letter_table(m.letter_frequencies_version)
