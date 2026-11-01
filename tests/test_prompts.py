import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from denckring import Lang, Report, Violation

from denckring_bench.levels import LengthVerdict
from denckring_bench.mint import Instance, mint, mintable_pool
from denckring_bench.prompts import (
    _FENCE_INSTRUCTION,
    _WORD_FLOOR,
    FEEDBACK_LANGS,
    FEEDBACK_TEMPLATE_VERSION,
    FORMAT_REPAIR_STATUSES,
    MAX_FEEDBACK_VALUE_CHARS,
    MAX_FEEDBACK_VIOLATIONS,
    PROMPT_LANGS,
    PROMPT_TEMPLATE_VERSION,
    is_feedback,
    render_feedback,
    render_format_feedback,
    render_prompt,
)
from denckring_bench.templates import data_dir, render_hint

#: The prompts of the first full live run (`runs/full-seed1-n1.json`), instance and first prompt,
#: rendered at prompt template version "1": easy prompts must still equal them byte for byte.
LIVE_RUN = Path(__file__).parent / "data" / "full-seed1-n1-prompts.json"

#: The module's own wrapper text, so the pin below fires when it changes.
FENCE = _FENCE_INSTRUCTION["en"]


def _pool_instances() -> list[Instance]:
    rows, _ = mintable_pool("en")
    return [mint(row.procedure_id, "en", seed) for row in rows for seed in (0, 7)]


def test_wrapper_text_is_pinned_to_the_template_version() -> None:
    # "2": the word-floor line (levels) joined the wrapper; "3": it names numerals; "4": R51's
    # palindrome and alphabetical_sentence lost the line at medium and hard; "5": the
    # templates of the rows that refuse a copy say so (denckring 0.4.0), and eodermdrome's
    # states its two-letter floor; "6": supervocalic asks for letters that need not be a real
    # word (R202). The fence instruction is unchanged.
    # English's entries only: German has its own version (spec D18, R193).
    english = ({"en": _FENCE_INSTRUCTION["en"]}, {"en": _WORD_FLOOR["en"]})
    assert (PROMPT_TEMPLATE_VERSION, *english) == (
        "6",
        {
            "en": "Write only the text itself. Put it inside a single fenced code block (```), "
            "with nothing else inside the block."
        },
        {"en": "Write at least {floor} words (numerals do not count)."},
    ), "wrapper text changed: bump PROMPT_TEMPLATE_VERSION and update this pin"


def _template_files_digest() -> str:
    """SHA-256 over the English `prompts.en.toml`, name and bytes.

    `.gitattributes` keeps these files LF in every checkout, so the bytes are the same on any
    platform. Another language's file has its own version (spec D18, R193), pinned in
    `tests/test_german_prompts.py`; before it existed this digest covered every
    `prompts.*.toml`, which was then the English file alone, so the pin is unchanged.
    """
    digest = hashlib.sha256()
    path = data_dir().joinpath("prompts.en.toml")
    digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def test_template_files_are_pinned_to_the_template_version() -> None:
    """Spec D7: the version covers the template text too, so any template edit forces a bump."""
    assert (PROMPT_TEMPLATE_VERSION, _template_files_digest()) == (
        "6",
        "96c2bdfbb6017c982cb0806e9817ed0cb1e605f31826bdcb498d90e70066a911",
    ), "template files changed: bump PROMPT_TEMPLATE_VERSION and update this pin"


#: Template edits since the first live run (version "1") on rows that run drew, by row: the
#: version that made the edit, and the text before and after it. The recorded prompt is the
#: current one with the edit undone, so every other byte stays held (ruling R144: version "5"
#: states eodermdrome's two-letter floor; R202: version "6" asks supervocalic for a string of
#: letters that need not be a real word).
EDITED_SINCE_FIRST_RUN: dict[str, tuple[str, str, str]] = {
    "eodermdrome": (
        "5",
        "Write a word or phrase, and nothing else,",
        "Write a word or phrase of at least two letters, and nothing else,",
    ),
    "supervocalic": (
        "6",
        "Write a word or phrase in which each of a, e, i, o and u appears exactly once in the "
        "whole text.",
        "Write a string of letters, as one word or several, in which each of a, e, i, o and u "
        "appears exactly once in the whole text; it need not be a real word.",
    ),
}


def _as_first_run(procedure_id: str, prompt: str) -> str:
    """`prompt` with any template edit made since the first live run undone."""
    if procedure_id not in EDITED_SINCE_FIRST_RUN:
        return prompt
    version, before, after = EDITED_SINCE_FIRST_RUN[procedure_id]
    assert int(version) <= int(PROMPT_TEMPLATE_VERSION)
    assert prompt.count(after) == 1, f"{procedure_id}: the version {version} edit is not there"
    return prompt.replace(after, before)


def _live_run_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = json.loads(LIVE_RUN.read_text(encoding="utf-8"))["pairs"]
    return pairs


def test_the_live_run_fixture_covers_the_run() -> None:
    data = json.loads(LIVE_RUN.read_text(encoding="utf-8"))
    # Version "2" only added the floor line, which no easy prompt carries: the recorded "1"
    # prompts are what easy must still produce.
    assert data["prompt_template_version"] == "1"
    assert len(data["pairs"]) == 44


@pytest.mark.parametrize(
    "pair", _live_run_pairs(), ids=lambda p: str(p["instance"]["procedure_id"])
)
def test_the_first_live_runs_prompts_are_reproduced_exactly(pair: dict[str, Any]) -> None:
    """The prompts that run measured stay reproducible from the bench's own templates."""
    instance = Instance.model_validate(pair["instance"])
    assert (instance.level, instance.word_floor) == ("easy", None)
    assert _as_first_run(instance.procedure_id, render_prompt(instance)) == pair["prompt"]


@pytest.mark.parametrize(
    "pair", _live_run_pairs(), ids=lambda p: str(p["instance"]["procedure_id"])
)
def test_easy_mints_the_first_live_runs_instance_and_prompt_from_its_seed(
    pair: dict[str, Any],
) -> None:
    """Easy is the pre-level benchmark: the same seed mints the same instance and prompt."""
    recorded = Instance.model_validate(pair["instance"])
    assert recorded.seed is not None
    minted = mint(recorded.procedure_id, "en", recorded.seed, "easy")
    assert minted == recorded
    assert _as_first_run(minted.procedure_id, render_prompt(minted)) == pair["prompt"]


def test_a_floored_prompt_states_the_floor_between_the_hint_and_the_fence() -> None:
    instance = Instance(
        procedure_id="lipogram",
        lang="en",
        params={"forbidden": "q"},
        seed=None,
        origin="minted",
        level="hard",
        word_floor=300,
    )
    hint = render_hint("lipogram", "en", {"forbidden": "q"})
    floor = "Write at least 300 words (numerals do not count)."
    assert render_prompt(instance) == f"{hint}\n\n{floor}\n\n{FENCE}"
    easy = instance.model_copy(update={"level": "easy", "word_floor": None})
    assert render_prompt(easy) == f"{hint}\n\n{FENCE}"


@pytest.mark.parametrize("level", ["medium", "hard"])
def test_a_prompt_mentions_a_length_exactly_when_the_instance_has_a_floor(level: str) -> None:
    rows, _ = mintable_pool("en")
    floored = 0
    for row in rows:
        instance = mint(row.procedure_id, "en", 5, level)  # type: ignore[arg-type]
        stated = "Write at least" in render_prompt(instance)
        assert stated == (instance.word_floor is not None), row.procedure_id
        floored += stated
    assert 0 < floored < len(rows), "both open and shaped rows are in the pool"


def test_wrapper_asks_for_exactly_one_fenced_block() -> None:
    assert "```" in FENCE
    assert "single" in FENCE


@pytest.mark.parametrize("instance", _pool_instances(), ids=lambda i: f"{i.procedure_id}-{i.seed}")
def test_prompt_carries_rendered_hint_and_fence_instruction(instance: Instance) -> None:
    hint = render_hint(instance.procedure_id, instance.lang, instance.params)
    prompt = render_prompt(instance)
    assert prompt.startswith(hint)
    assert prompt.endswith(FENCE)
    assert not re.search(r"\{[A-Za-z_]\w*\}", prompt)


def test_non_default_parameter_is_visible() -> None:
    instance = Instance(
        procedure_id="lipogram", lang="en", params={"forbidden": "q"}, seed=None, origin="minted"
    )
    prompt = render_prompt(instance)
    assert render_hint("lipogram", "en", {"forbidden": "q"}) in prompt
    other = Instance(
        procedure_id="lipogram", lang="en", params={"forbidden": "e"}, seed=None, origin="minted"
    )
    assert prompt != render_prompt(other)


@pytest.mark.parametrize("lang", ["en", "de"])
def test_supervocalic_asks_for_letters_that_need_not_be_a_real_word(lang: Lang) -> None:
    """R202: the prompt says the string need not be a real word, so a model is not scored
    down for a nonword the checker accepts."""
    clause = {"en": "it need not be a real word", "de": "sie muss kein echtes Wort sein"}[lang]
    instance = Instance(
        procedure_id="supervocalic", lang=lang, params={}, seed=None, origin="minted"
    )
    assert clause in render_prompt(instance)


def test_deterministic() -> None:
    instance = mint("lipogram", "en", seed=3)
    assert render_prompt(instance) == render_prompt(instance)


def test_unsupported_language_raises() -> None:
    instance = Instance(procedure_id="lipogram", lang="fr", params={}, seed=None, origin="minted")
    with pytest.raises(ValueError, match="'fr'"):
        render_prompt(instance)


# --- repair feedback (spec D5, ruling R31) --------------------------------------------------


def _report(violations: list[Violation], score: float = 0.25) -> Report:
    return Report(procedure="lipogram", satisfied=False, score=score, violations=violations)


def test_feedback_text_is_pinned_to_the_feedback_version() -> None:
    report = _report(
        [
            Violation(rule="letter", found="e", expected="no 'e'", offset=3),
            Violation(rule="count", found="", expected="14 lines"),
        ]
    )
    assert (FEEDBACK_TEMPLATE_VERSION, render_feedback(report, "en")) == (
        "5",
        "A checker found that your text does not meet the constraint. Revise it.\n"
        "Score: 0.250 (1.000 means the constraint is met).\n"
        '- rule letter, found "e", expected "no \'e\'", '
        "at character 3 of your text, counting from 0\n"
        '- rule count, expected "14 lines"\n'
        "\n" + FENCE,
    ), "feedback text changed: bump FEEDBACK_TEMPLATE_VERSION and update this pin"


def test_floor_feedback_text_is_pinned_to_the_feedback_version() -> None:
    report = _report([Violation(rule="letter", found="e", expected="no 'e'")], score=0.5)
    length = LengthVerdict(words=75, floor=300, met=False)
    assert (FEEDBACK_TEMPLATE_VERSION, render_feedback(report, "en", length)) == (
        "5",
        "A checker found that your text does not meet the constraint. Revise it.\n"
        "Score: 0.125 (1.000 means the constraint is met).\n"
        '- rule below_word_floor, found "75 words", expected "at least 300 words"\n'
        '- rule letter, found "e", expected "no \'e\'"\n'
        "\n" + FENCE,
    ), "feedback text changed: bump FEEDBACK_TEMPLATE_VERSION and update this pin"


def test_a_missed_floor_alone_is_fed_back_with_the_floor_and_the_count() -> None:
    satisfied = Report(procedure="lipogram", satisfied=True, score=1.0, violations=[])
    lines = render_feedback(satisfied, "en", LengthVerdict(words=40, floor=100, met=False))
    assert is_feedback(lines)
    assert "checker" not in lines.splitlines()[0]
    assert lines.splitlines()[0:3] == [
        "Your text meets the constraint but is too short. Revise it.",
        "Score: 0.400 (1.000 means the constraint is met).",
        '- rule below_word_floor, found "40 words", expected "at least 100 words"',
    ]


def test_a_met_floor_adds_no_line_and_never_shows_as_perfect() -> None:
    report = _report([Violation(rule="r", found="", expected="")], score=0.9999)
    met = render_feedback(report, "en", LengthVerdict(words=100, floor=100, met=True))
    assert met == render_feedback(report, "en")
    assert "Score: 0.999 " in met
    # A floor missed by a hair still never reads as perfect.
    satisfied = Report(procedure="lipogram", satisfied=True, score=1.0, violations=[])
    close = render_feedback(satisfied, "en", LengthVerdict(words=29999, floor=30000, met=False))
    assert "Score: 0.999 " in close


def test_the_floor_line_survives_the_violation_cap() -> None:
    many = [Violation(rule=f"r{i}", found="", expected="") for i in range(50)]
    text = render_feedback(_report(many), "en", LengthVerdict(words=1, floor=100, met=False))
    assert "below_word_floor" in text


def test_format_feedback_text_is_pinned_to_the_feedback_version() -> None:
    assert (
        FEEDBACK_TEMPLATE_VERSION,
        render_format_feedback("empty", "en"),
        render_format_feedback("ambiguous", "en"),
    ) == (
        "5",
        "Your answer contained no text to check: it was empty, or its fenced block was. "
        "Write the text again.\n\n" + FENCE,
        "Your answer could not be checked because it did not contain exactly one fenced "
        "code block: it had more than one, or one that was never closed. Write the text "
        "again.\n\n" + FENCE,
    ), "format feedback changed: bump FEEDBACK_TEMPLATE_VERSION and update this pin"


def test_format_feedback_covers_exactly_the_repaired_statuses_and_is_feedback() -> None:
    for status in FORMAT_REPAIR_STATUSES:
        assert is_feedback(render_format_feedback(status, "en"))
    for status in ("fenced", "bare", "refused"):
        with pytest.raises(ValueError, match=status):
            render_format_feedback(status, "en")
    with pytest.raises(ValueError, match="'fr'"):
        render_format_feedback("empty", "fr")


def test_feedback_ends_with_the_first_prompts_fence_instruction() -> None:
    instance = mint("lipogram", "en", seed=3)
    first = render_prompt(instance)
    feedback = render_feedback(_report([Violation(rule="r", found="f", expected="e")]), "en")
    assert first.endswith(FENCE) and feedback.endswith(FENCE)


def test_feedback_gives_only_the_fields_that_are_set() -> None:
    bare = render_feedback(_report([Violation(rule="only-rule", found="", expected="")]), "en")
    assert bare.splitlines()[2] == "- rule only-rule"
    full = render_feedback(
        _report([Violation(rule="r", found="x", expected="y", offset=0)]), "en"
    ).splitlines()[2]
    offset = "at character 0 of your text, counting from 0"
    assert all(part in full for part in ("rule r", 'found "x"', 'expected "y"', offset))


def test_one_line_per_violation_whatever_the_found_text_holds() -> None:
    violations = [Violation(rule="r", found="two\nlines", expected='a "quote"')]
    lines = render_feedback(_report(violations), "en").splitlines()
    assert lines[2].startswith("- rule r") and "two\\nlines" in lines[2]
    assert not lines[3], "the violation list is followed by the blank line before the fence"


@pytest.mark.parametrize("count", [0, 1, MAX_FEEDBACK_VIOLATIONS, MAX_FEEDBACK_VIOLATIONS + 7])
def test_violations_are_capped_and_the_rest_counted(count: int) -> None:
    violations = [Violation(rule=f"r{i}", found="f", expected="e") for i in range(count)]
    lines = render_feedback(_report(violations), "en").splitlines()
    listed = [line for line in lines if line.startswith("- ")]
    assert [line.split(",")[0] for line in listed] == [
        f"- rule r{i}" for i in range(min(count, MAX_FEEDBACK_VIOLATIONS))
    ]
    hidden = count - len(listed)
    assert (f"... and {hidden} more" in lines) == (hidden > 0)


def test_feedback_is_rendered_from_the_report_alone() -> None:
    report = _report([Violation(rule="r", found="f", expected="e")], score=0.5)
    assert render_feedback(report, "en") == render_feedback(report.model_copy(), "en")
    assert "Score: 0.500" in render_feedback(report, "en")


def test_feedback_in_an_unsupported_language_raises() -> None:
    with pytest.raises(ValueError, match="'fr'"):
        render_feedback(_report([]), "fr")


def test_feedback_exists_for_every_prompt_language() -> None:
    assert set(FEEDBACK_LANGS) == set(PROMPT_LANGS)


@pytest.mark.parametrize("instance", _pool_instances(), ids=lambda i: f"{i.procedure_id}-{i.seed}")
def test_a_first_prompt_is_never_taken_for_feedback(instance: Instance) -> None:
    assert not is_feedback(render_prompt(instance))


def test_feedback_is_recognised() -> None:
    assert is_feedback(render_feedback(_report([]), "en"))


@pytest.mark.parametrize("score", [0.9995, 0.99951, 0.99999999])
def test_an_unsatisfied_score_never_prints_as_perfect(score: float) -> None:
    report = _report([Violation(rule="r", found="f", expected="e")], score=score)
    score_line = render_feedback(report, "en").splitlines()[1]
    assert not score_line.startswith("Score: 1.000"), score_line


def test_long_values_are_cut_with_an_ellipsis() -> None:
    long = "x" * (MAX_FEEDBACK_VALUE_CHARS * 5)
    line = render_feedback(
        _report([Violation(rule="r", found=long, expected=long)]), "en"
    ).splitlines()[2]
    cut = "x" * MAX_FEEDBACK_VALUE_CHARS + "…"
    assert line == f'- rule r, found "{cut}", expected "{cut}"'
    exact = "y" * MAX_FEEDBACK_VALUE_CHARS
    kept = render_feedback(_report([Violation(rule="r", found=exact, expected="e")]), "en")
    assert f'found "{exact}"' in kept, "a value at the cap is kept whole"
