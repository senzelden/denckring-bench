"""The lipogram length ladder (spec D11 §1): the rungs and their window, paired draws, the
witness proof, the window's grading and feedback, the per-rung aggregates, λ and W50, the
manifest, the snapshot and the CLI. The template's D6 guards are in `test_templates.py`. No
network."""

import hashlib
import json
import math
import re
from collections.abc import Callable
from datetime import UTC, datetime
from fractions import Fraction
from itertools import cycle, islice
from pathlib import Path
from typing import Any

import pytest
import versioned_snapshot
from denckring import Report, check
from typer.testing import CliRunner

import denckring_bench.cli as cli_module
from denckring_bench.cli import app
from denckring_bench.fakes import stray_letter, stray_letter_fake, witness_fake
from denckring_bench.letters import LetterAvoidance, SlipRate
from denckring_bench.levels import (
    ABOVE_WORD_CEILING,
    BELOW_WORD_FLOOR,
    LengthVerdict,
    count_words,
    length_verdict,
)
from denckring_bench.lipograms import (
    CEILING_TENTHS,
    LENGTH_SET_SIZE,
    LENGTHS,
    LIPOGRAM_WORDS,
    PROCEDURE_ID,
    ceiling_of,
    drawing_constants,
    length_constants,
    lipogram_rows,
    mint_length_lipogram,
    mint_lipogram,
    witness,
)
from denckring_bench.manifest import InstanceRecord, Manifest, RunResult
from denckring_bench.mint import Instance
from denckring_bench.models import FakeModel, SamplingParams
from denckring_bench.prompts import (
    _CEILING_FEEDBACK,
    _FENCE_INSTRUCTION,
    _WORD_FLOOR,
    LIPOGRAM_LENGTH_TEMPLATE_VERSION,
    LIPOGRAM_TEMPLATE_VERSION,
    is_feedback,
    render_feedback,
    render_prompt,
)
from denckring_bench.run import instance_seed, plan_instances, run
from denckring_bench.stats import poisson_interval
from denckring_bench.taxonomy import failure_class
from denckring_bench.templates import (
    lipogram_length_template_path,
    render_hint,
    show_letters,
)

#: Seeds per rung the proof and pairing tests run over.
PROOF_SEEDS = range(30)

PARAMS = SamplingParams(max_tokens=64)
CLOCK = datetime(2026, 10, 3, tzinfo=UTC)


def _plan(n: int = 1, seed: int = 1) -> list[Instance]:
    rows = lipogram_rows("en", "length")[0]
    plan = plan_instances(
        rows, lang="en", seed=seed, n=n, origin="minted", suite="lipograms", ladder="length"
    )
    assert all(isinstance(i, Instance) for i in plan)
    return list(plan)


def _run(fake: Any, *, n: int = 1, repair_rounds: int = 0) -> RunResult:
    rows = lipogram_rows("en", "length")[0]
    model: FakeModel = fake(_plan(n))
    return run(
        rows, model, PARAMS, lang="en", seed=1, n=n, origin="minted", limit=None, excluded=[],
        clock=lambda: CLOCK, repair_rounds=repair_rounds, suite="lipograms", ladder="length",
    )  # fmt: skip


def _answering(texts: Callable[[int, Instance], str]) -> Callable[[list[Instance]], FakeModel]:
    """A fake answering the i-th planned instance with `texts(i, instance)` in a fence, and
    every repair prompt with a clean answer at the floor."""

    def build(plan: list[Instance]) -> FakeModel:
        responses = {render_prompt(t): f"```\n{texts(i, t)}\n```" for i, t in enumerate(plan)}
        return FakeModel(
            lambda p: "```\nshort\n```" if is_feedback(p) else responses[p], id="answering"
        )

    return build


def _instance(record: InstanceRecord) -> Instance:
    assert isinstance(record.instance, Instance)
    return record.instance


def _answer(record: InstanceRecord) -> tuple[Report, str, int]:
    """A scored record's `(report, forbidden, words)`, as the letter metrics take it."""
    assert record.report is not None and record.length is not None
    return record.report, _instance(record).params["forbidden"], record.length.words


def _words(instance: Instance, count: int) -> str:
    """`count` words of the instance's witness vocabulary: clean, any length."""
    return " ".join(islice(cycle(witness(instance).split()), count))


# --- the rungs and the draw -----------------------------------------------------------------


def test_the_constants_are_spec_d11s() -> None:
    assert LENGTHS == (75, 150, 300, 600)
    assert LENGTH_SET_SIZE == 2
    assert {w: ceiling_of(w) for w in LENGTHS} == {75: 83, 150: 165, 300: 330, 600: 660}


def test_the_ceiling_is_ceil_of_one_point_one_w_exactly() -> None:
    """In integers: float `math.ceil(1.1 * 150)` is 166."""
    assert CEILING_TENTHS == 11
    for words in range(1, 2001):
        assert ceiling_of(words) == math.ceil(Fraction(11, 10) * words), words


@pytest.mark.parametrize("seed", PROOF_SEEDS)
def test_one_seed_forbids_the_same_set_at_every_length_as_d10_draws_it(seed: int) -> None:
    """Ruling R95: the rungs are paired, and each set is D10's two-letter draw for the seed."""
    sets = {words: mint_length_lipogram(words, "en", seed).params for words in LENGTHS}
    assert set(map(json.dumps, sets.values())) == {json.dumps(mint_lipogram(2, "en", seed).params)}
    assert len(sets[LENGTHS[0]]["forbidden"]) == LENGTH_SET_SIZE


def test_the_sets_vary_across_seeds() -> None:
    drawn = {mint_length_lipogram(150, "en", seed).params["forbidden"] for seed in PROOF_SEEDS}
    assert len(drawn) > 1


@pytest.mark.parametrize("words", LENGTHS)
def test_every_witness_passes_the_checker_and_fits_the_window(words: int) -> None:
    for seed in PROOF_SEEDS:
        instance = mint_length_lipogram(words, "en", seed)
        text = witness(instance)
        assert check(PROCEDURE_ID, text, lang="en", **instance.params).satisfied
        assert words <= count_words(text, "en") <= ceiling_of(words)


def test_a_rung_off_the_ladder_is_refused() -> None:
    with pytest.raises(ValueError, match="length rung"):
        mint_length_lipogram(100, "en", 1)


def test_a_witness_above_the_ceiling_fails_the_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red-proof of the ceiling in the proof: a witness one word past it is a mismatch."""
    import denckring_bench.lipograms as lipograms_module

    monkeypatch.setattr(
        lipograms_module, "floor_words", lambda i: ceiling_of(i.words) + 1 if i.words else 150
    )
    with pytest.raises(lipograms_module.LipogramMismatch):
        mint_length_lipogram(75, "en", 1)


# --- the instance ---------------------------------------------------------------------------


def test_a_rung_is_on_the_instance_and_only_a_lipogram_has_one() -> None:
    instance = mint_length_lipogram(300, "en", 1)
    assert instance.words == 300 and instance.word_floor is None
    data = json.loads(instance.model_dump_json())
    assert data["words"] == 300 and data["suite"] == "lipograms"
    assert Instance.model_validate(data) == instance
    assert "words" not in json.loads(mint_lipogram(2, "en", 1).model_dump_json())
    base = {k: v for k, v in data.items() if k not in ("suite", "words")}
    with pytest.raises(ValueError, match="rung"):
        Instance.model_validate({**base, "words": 300})
    with pytest.raises(ValueError, match="rung"):
        Instance.model_validate({**data, "words": 0})


# --- the prompt -----------------------------------------------------------------------------


@pytest.mark.parametrize("words", LENGTHS)
def test_the_prompt_states_the_window_then_the_fence_instruction(words: int) -> None:
    instance = mint_length_lipogram(words, "en", 2)
    task = render_hint(
        PROCEDURE_ID,
        "en",
        instance.params,
        suite="lipograms",
        stated={"words": words, "ceiling": ceiling_of(words)},
        ladder="length",
    )
    assert render_prompt(instance) == f"{task}\n\n{_FENCE_INSTRUCTION['en']}"
    (rule,) = re.findall(r"\(.*\)", _WORD_FLOOR["en"])
    assert f"at least {words} and at most {ceiling_of(words)} words {rule}" in task
    assert show_letters(instance.params["forbidden"]) in task


def test_the_window_is_stated_not_a_parameter() -> None:
    with pytest.raises(ValueError, match="no placeholders"):
        render_hint(PROCEDURE_ID, "en", {"forbidden": "et"}, suite="lipograms", stated={
            "words": 150, "ceiling": 165,
        })  # fmt: skip
    with pytest.raises(ValueError, match="lipogram suite"):
        render_hint(PROCEDURE_ID, "en", {"forbidden": "et"}, ladder="length")


def test_the_size_ladder_prompt_is_unchanged_beside_it() -> None:
    """The size ladder's prompt is D10's: one floor, no ceiling."""
    prompt = render_prompt(mint_lipogram(2, "en", 1))
    assert f"at least {LIPOGRAM_WORDS} words (numerals" in prompt and "at most" not in prompt


# --- grading --------------------------------------------------------------------------------


def test_a_verdict_with_a_ceiling_is_met_only_inside_the_window() -> None:
    verdicts = [length_verdict(" ".join(["go"] * k), 3, "en", 4) for k in (2, 3, 4, 5)]
    assert [v is not None and v.met for v in verdicts] == [False, True, True, False]
    with pytest.raises(ValueError, match="ceiling"):
        LengthVerdict(words=3, floor=3, met=True, ceiling=2)
    with pytest.raises(ValueError, match="met"):
        LengthVerdict(words=5, floor=3, met=True, ceiling=4)
    with pytest.raises(ValueError, match="floor"):
        length_verdict("go", None, "en", 4)


def test_a_ceiling_breach_scores_the_share_the_window_holds() -> None:
    """Ruling R94: above the ceiling the factor is ceiling/words, below the floor words/floor."""
    assert LengthVerdict(words=200, floor=150, met=False, ceiling=165).factor == 165 / 200
    assert LengthVerdict(words=100, floor=150, met=False, ceiling=165).factor == 100 / 150
    assert LengthVerdict(words=165, floor=150, met=True, ceiling=165).factor == 1.0


def test_a_verdict_without_a_ceiling_serialises_as_before() -> None:
    verdict = LengthVerdict(words=10, floor=5, met=True)
    assert json.loads(verdict.model_dump_json()) == {"words": 10, "floor": 5, "met": True}
    capped = LengthVerdict(words=10, floor=5, met=True, ceiling=11)
    assert json.loads(capped.model_dump_json())["ceiling"] == 11


def test_an_answer_above_its_ceiling_fails_with_its_own_rule() -> None:
    over = {w: ceiling_of(w) + 7 for w in LENGTHS}
    agg = _run(_answering(lambda i, t: _words(t, over[t.words or 0]))).aggregates
    assert agg.pass_at_1 == 0.0 and agg.checker_pass_at_1 == 1.0
    assert agg.violation_rules == {ABOVE_WORD_CEILING: len(LENGTHS)}
    assert agg.failure_classes == {failure_class(ABOVE_WORD_CEILING): len(LENGTHS)}
    assert failure_class(ABOVE_WORD_CEILING) == "length"
    assert agg.by_words is not None
    for words, rung in agg.by_words.items():
        assert rung.score_at_1 == pytest.approx(ceiling_of(int(words)) / over[int(words)])


def test_the_window_ends_pass_and_one_word_past_them_fails() -> None:
    """At W and at the ceiling an answer passes; at W - 1 it misses the floor."""
    ends: list[Callable[[int], int]] = [lambda w: w, ceiling_of, lambda w: w - 1]
    agg = _run(_answering(lambda i, t: _words(t, ends[i % 3](t.words or 0))), n=3).aggregates
    assert agg.violation_rules == {BELOW_WORD_FLOOR: len(LENGTHS)}
    assert agg.by_words is not None
    assert all(rung.pass_at_1 == pytest.approx(2 / 3) for rung in agg.by_words.values())


def test_a_ceiling_breach_is_fed_back_as_too_long() -> None:
    instance = mint_length_lipogram(75, "en", 1)
    text = _words(instance, 90)
    report = check(PROCEDURE_ID, text, lang="en", **instance.params)
    verdict = length_verdict(text, 75, "en", ceiling_of(75))
    feedback = render_feedback(report, "en", verdict)
    assert feedback.startswith(_CEILING_FEEDBACK["en"]["ceiling_lead"] + "\n")
    assert '- rule above_word_ceiling, found "90 words", expected "at most 83 words"' in feedback
    assert "Score: 0.922" in feedback and is_feedback(feedback)
    failed = check(PROCEDURE_ID, stray_letter(instance) + " " + text, lang="en", **instance.params)
    assert not failed.satisfied
    assert render_feedback(failed, "en", verdict).startswith("A checker found")


def test_a_length_run_repairs_a_ceiling_breach() -> None:
    result = _run(_answering(lambda i, t: _words(t, ceiling_of(t.words or 0) + 1)), repair_rounds=1)
    for record in result.records:
        (repair,) = record.repairs
        assert record.report is not None and record.length is not None
        assert repair.prompt == render_feedback(record.report, "en", record.length)
        assert ABOVE_WORD_CEILING in repair.prompt


# --- aggregates -----------------------------------------------------------------------------


def test_a_clean_run_passes_every_rung_and_slips_never() -> None:
    agg = _run(witness_fake, n=2).aggregates
    assert agg.by_words is not None and list(agg.by_words) == [str(w) for w in LENGTHS]
    for words, rung in agg.by_words.items():
        assert (rung.floor, rung.ceiling) == (int(words), ceiling_of(int(words)))
        assert (rung.scored, rung.pass_at_1, rung.pass_at_1_high) == (2, 1.0, 1.0)
        assert rung.letter_avoidance.hits == 0
    assert agg.by_size is None, "a length run's rungs are by words"
    slip = agg.slip_rate
    assert slip is not None and (slip.hits, slip.rate, slip.w50) == (0, 0.0, None)
    assert slip.w50_low is not None, "a clean run still bounds W50 below (R99)"


def test_by_words_is_each_rungs_wilson_and_letter_metrics() -> None:
    """One stray letter in every other answer: per rung, pass@1 one half with its Wilson
    interval, and the letter metrics over the rung's answers alone."""
    second = instance_seed(1, 1)
    fake = _answering(lambda i, t: stray_letter(t) if t.seed == second else witness(t))
    result = _run(fake, n=2)
    assert result.aggregates.by_words is not None
    for words, rung in result.aggregates.by_words.items():
        assert (rung.scored, rung.pass_at_1) == (2, 0.5)
        assert (rung.pass_at_1_low, rung.pass_at_1_high) == pytest.approx(
            (0.0945, 0.9055), abs=1e-4
        )
        mine = [_answer(r) for r in result.records if _instance(r).words == int(words)]
        expected = LetterAvoidance.from_answers(mine)
        assert rung.letter_avoidance == expected and expected.hits == 1


def test_the_slip_rate_is_pooled_hits_over_pooled_words_and_w50_follows() -> None:
    """λ is the Poisson rate's maximum-likelihood estimate with words as exposure: pooled hits
    over pooled words, not a mean of per-answer rates; W50 = ln 2 / λ, its interval λ's mapped."""
    hits_by_rung = {75: 0, 150: 1, 300: 2, 600: 6}

    def text(i: int, t: Instance) -> str:
        clean = witness(t).split()
        letter = t.params["forbidden"][0]
        for k in range(hits_by_rung[t.words or 0]):
            clean[k] = letter + clean[k]
        return " ".join(clean)

    result = _run(_answering(text))
    slip = result.aggregates.slip_rate
    assert slip is not None
    words = sum(_answer(r)[2] for r in result.records)
    assert (slip.hits, slip.words, slip.answers) == (9, words, len(LENGTHS))
    assert slip.rate == 9 / words
    mean_of_rates = sum(h / w for w, h in hits_by_rung.items()) / len(LENGTHS)
    assert slip.rate != pytest.approx(mean_of_rates)
    assert slip.w50 == pytest.approx(math.log(2) / slip.rate)
    letters = result.aggregates.letter_avoidance
    assert letters is not None
    low, high = letters.hits_per_100_words_low, letters.hits_per_100_words_high
    assert low is not None and high is not None and slip.rate_low is not None
    assert (slip.rate_low, slip.rate_high) == pytest.approx((low / 100, high / 100))
    assert slip.w50_low == pytest.approx(math.log(2) / (high / 100))
    if slip.rate_low > 0:
        assert slip.w50_high == pytest.approx(math.log(2) / slip.rate_low)
    else:
        assert slip.w50_high is None
    assert slip.w50 is not None and slip.w50_low is not None
    assert slip.w50_low <= slip.w50 <= (slip.w50_high or math.inf)


def test_a_clean_run_bounds_w50_below_and_leaves_it_unbounded_above() -> None:
    """Ruling R99: no hit in N words is no proof of unbounded vigilance. λ's upper end is
    Garwood's 3.689 / N, so W50 is at least ln 2 * N / 3.689, while its point estimate and upper
    end are unbounded."""
    result = _run(witness_fake, n=2)
    slip = result.aggregates.slip_rate
    assert slip is not None and slip.hits == 0 and slip.words > 0
    garwood = -math.log(0.025)
    assert (slip.rate, slip.rate_low) == (0.0, 0.0)
    assert slip.rate_high == pytest.approx(garwood / slip.words)
    assert slip.w50_low == pytest.approx(math.log(2) * slip.words / garwood)
    assert (slip.w50, slip.w50_high) == (None, None)
    assert result.aggregates.by_words is not None
    for rung in result.aggregates.by_words.values():
        letters = rung.letter_avoidance
        assert letters.hits_per_100_words_high == pytest.approx(100 * garwood / letters.words)


def test_one_answer_gets_garwoods_interval() -> None:
    """Ruling R99: under two answers there is no answer-level interval; Garwood's stands."""
    instance = mint_length_lipogram(300, "en", 1)
    text = stray_letter(instance)
    report = check(PROCEDURE_ID, text, lang="en", **instance.params)
    one = LetterAvoidance.from_answers([(report, instance.params["forbidden"], 300)])
    slip = SlipRate.from_avoidance(one)
    assert slip.w50 == pytest.approx(math.log(2) / (1 / 300))
    low, high = poisson_interval(1)
    assert (slip.rate_low, slip.rate_high) == pytest.approx((low / 300, high / 300))
    assert slip.w50_low == pytest.approx(math.log(2) * 300 / high)
    assert slip.w50_high == pytest.approx(math.log(2) * 300 / low)


def test_a_size_run_has_no_length_aggregates() -> None:
    rows = lipogram_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="lipograms")
    result = run(
        rows, witness_fake(list(plan)), PARAMS, lang="en", seed=1, n=1, origin="minted",
        limit=None, excluded=[], clock=lambda: CLOCK, suite="lipograms",
    )  # fmt: skip
    data = json.loads(result.model_dump_json())
    assert not {"by_words", "slip_rate"} & set(data["aggregates"])
    assert "lipogram_length_template_version" not in data["manifest"]
    assert data["manifest"]["ladder"] == "size"
    assert all("ceiling" not in r["length"] for r in data["records"])


# --- the plan and the manifest --------------------------------------------------------------


def test_the_plan_is_each_seeds_every_length_in_turn() -> None:
    """Ruling R134: seed-major, so one seed's rungs are adjacent and a limit keeps them."""
    plan = _plan(n=3, seed=5)
    assert [i.words for i in plan] == [w for _ in range(3) for w in LENGTHS]
    assert [i.seed for i in plan] == [instance_seed(5, k) for k in range(3) for _ in LENGTHS]


def test_only_the_lipogram_suite_has_a_length_ladder() -> None:
    with pytest.raises(ValueError, match="lipogram suite"):
        plan_instances([], lang="en", seed=1, n=1, origin="minted", ladder="length")


def test_a_length_run_records_its_ladder_version_and_constants() -> None:
    result = _run(witness_fake)
    m = result.manifest
    assert (m.suite, m.ladder, m.lipogram_ladder) == ("lipograms", "length", "length")
    assert m.lipogram_length_template_version == LIPOGRAM_LENGTH_TEMPLATE_VERSION
    assert m.lipogram_template_version == LIPOGRAM_TEMPLATE_VERSION
    assert m.lipogram_constants == length_constants()
    assert m.word_floor is None, "a floor per rung"
    assert RunResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    "change",
    [
        {"lipogram_length_template_version": None},
        {"ladder": "size"},
        {"ladder": None},
        {"lipogram_constants": drawing_constants()},
        {"word_floor": 150},
        {"suite": None, "lipogram_template_version": None, "lipogram_constants": None,
         "letter_frequencies_version": None},
    ],
)  # fmt: skip
def test_a_manifest_refuses_an_inconsistent_ladder(change: dict[str, Any]) -> None:
    manifest = _run(witness_fake).manifest.model_dump()
    Manifest.model_validate(manifest)
    with pytest.raises(ValueError, match="ladder|lengths|word_floor"):
        Manifest.model_validate({**manifest, **change})


def test_a_size_manifest_refuses_the_length_fields() -> None:
    rows = lipogram_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="lipograms")
    manifest = run(
        rows, witness_fake(list(plan)), PARAMS, lang="en", seed=1, n=1, origin="minted",
        limit=None, excluded=[], clock=lambda: CLOCK, suite="lipograms",
    ).manifest.model_dump()  # fmt: skip
    for change in (
        {"lipogram_length_template_version": "1"},
        {"lipogram_constants": length_constants()},
    ):
        with pytest.raises(ValueError, match="ladder|lengths"):
            Manifest.model_validate({**manifest, **change})
    old = {k: v for k, v in manifest.items() if k != "ladder"}
    assert Manifest.model_validate(old).lipogram_ladder == "size", "written before ladders"


def test_a_result_refuses_records_of_another_ladder_or_window() -> None:
    data = json.loads(_run(witness_fake).model_dump_json())
    record = data["records"][0]
    stray = {**record, "instance": {**record["instance"], "words": 100}}
    with pytest.raises(ValueError, match="ladder record"):
        RunResult.model_validate({**data, "records": [stray]})
    sized = {k: v for k, v in record["instance"].items() if k != "words"}
    with pytest.raises(ValueError, match="ladder record"):
        RunResult.model_validate({**data, "records": [{**record, "instance": sized}]})
    length = {**record["length"], "ceiling": record["length"]["ceiling"] + 1}
    with pytest.raises(ValueError, match="window"):
        RunResult.model_validate({**data, "records": [{**record, "length": length}]})


# --- the version and the snapshot -----------------------------------------------------------


def _length_digest() -> str:
    path = lipogram_length_template_path("en")
    constants = json.dumps(length_constants(), sort_keys=True)
    # English's entry only: German has its own version (spec D18, R193).
    feedback = json.dumps({"en": _CEILING_FEEDBACK["en"]}, sort_keys=True)
    payload = b"\0".join([path.read_bytes(), constants.encode(), feedback.encode()])
    return hashlib.sha256(payload).hexdigest()


def test_length_text_and_draws_are_pinned_to_their_version() -> None:
    """The version covers the ladder's template file, its constants (D10's with them), its
    window feedback and the letters' rendering: a change forces a bump."""
    assert (
        LIPOGRAM_LENGTH_TEMPLATE_VERSION,
        show_letters("r"),
        show_letters("ab"),
        _length_digest(),
    ) == (
        "1",
        'the letter "r"',
        'any of the letters "a", "b"',
        "c3fb606a1548e232c515b7254dc5c7df97fcd39c1e519d518efae88f680bb6a4",
    ), "length-ladder text or draws changed: bump LIPOGRAM_LENGTH_TEMPLATE_VERSION, update this"


#: Every length, seeds `SNAPSHOT_SEEDS`: each instance's JSON and its prompt, with the digest the
#: pin above covers, written at the version it records, with an append-only history. Apart from
#: the size ladder's snapshot (ruling R93), which never moves with it. Regenerate after a
#: deliberate change, with the version bumped first:
#: `uv run python -c "import test_length_ladder as t; t.write_snapshot()"` from `tests/`.
SNAPSHOT = Path(__file__).parent / "data" / "lipogram-length-snapshot.json"
SNAPSHOT_SEEDS = (1, 2)


def _snapshot_versions() -> dict[str, str]:
    return {"lipogram_length_template_version": LIPOGRAM_LENGTH_TEMPLATE_VERSION}


def _snapshot() -> dict[str, Any]:
    entries = [
        {"instance": json.loads(i.model_dump_json()), "prompt": render_prompt(i)}
        for words in LENGTHS
        for seed in SNAPSHOT_SEEDS
        for i in [mint_length_lipogram(words, "en", seed)]
    ]
    return {"text": {"templates_and_constants": _length_digest()}, "entries": entries}


def write_snapshot() -> None:
    versioned_snapshot.write(SNAPSHOT, _snapshot_versions(), _snapshot())


def test_length_instances_and_prompts_match_their_snapshot() -> None:
    versioned_snapshot.check(SNAPSHOT, _snapshot_versions(), _snapshot())


# --- the CLI --------------------------------------------------------------------------------


def test_a_fake_length_run_passes_and_says_so(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    args = ["run", "--fake", "--seed", "1", "--suite", "lipograms", "--ladder", "length"]
    result = CliRunner().invoke(app, [*args, "--n", "2", "--out", str(out)])
    assert result.exit_code == 0, result.output
    windows = " ".join(f"{w}-{ceiling_of(w)}" for w in LENGTHS)
    assert f"suite=lipograms ladder=length windows={windows}" in result.output
    for words in LENGTHS:
        assert f"rung {words}-{ceiling_of(words)} words: scored=2 pass@1=1.000" in result.output
    assert "slip rate per word=0.00000" in result.output
    assert re.search(
        r"W50 at a constant slip rate=unbounded words \(\d+-unbounded\)", result.output
    )
    assert "0.000-0.000" not in result.output, "no zero-width interval at zero hits (R99)"
    assert "pass@1 by size" not in result.output
    loaded = RunResult.load(out)
    assert loaded.manifest.ladder == "length" and len(loaded.records) == 2 * len(LENGTHS)


def test_the_length_summary_prints_the_rate_and_w50(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = _run(stray_letter_fake, n=2)
    cli_module._summary(result, tmp_path / "result.json")
    out = capsys.readouterr().out
    slip = result.aggregates.slip_rate
    assert slip is not None and slip.w50 is not None
    assert f"slip rate per word={slip.rate:.5f}" in out
    assert f"W50 at a constant slip rate={slip.w50:.0f} words" in out
    assert "rung 75-83 words: scored=2 pass@1=0.000" in out


@pytest.mark.parametrize(
    ("args", "hint"),
    [
        (["--ladder", "length"], "--ladder"),
        (["--suite", "transforms", "--ladder", "length"], "--ladder"),
        (["--suite", "lipograms", "--ladder", "height"], "--ladder"),
    ],
)
def test_a_ladder_outside_the_lipogram_suite_is_a_usage_error(
    tmp_path: Path, args: list[str], hint: str
) -> None:
    out = tmp_path / "result.json"
    result = CliRunner().invoke(app, ["run", "--fake", "--seed", "1", *args, "--out", str(out)])
    assert result.exit_code == 2 and hint in result.output and not out.exists()
