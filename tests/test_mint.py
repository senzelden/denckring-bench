"""Minting rules (spec D2), asserted through the bench's renderer and upstream's checker."""

import json
import random
from typing import Any

import denckring
import pytest
from denckring import InvalidParams, Lang, get, pack_provenance

from denckring_bench import mint as mint_module
from denckring_bench.mint import (
    Instance,
    NoLexiconDigest,
    Unmintable,
    from_fixture,
    mint,
    mintable_pool,
    word_source,
)
from denckring_bench.prompts import render_prompt
from denckring_bench.templates import placeholders, render_hint, template
from denckring_bench.tiers import Row, met_cases, phase1_pool

SEEDS = (0, 1, 2, 7, 1234)


@pytest.fixture(scope="module")
def mintable() -> list[Row]:
    rows, _ = mintable_pool("en")
    return rows


def _placeholders(pid: str) -> set[str]:
    text = template(pid, "en")
    assert text is not None, pid
    return set(placeholders(text))


def test_same_seed_gives_the_same_instance(mintable: list[Row]) -> None:
    for row in mintable:
        assert mint(row.procedure_id, "en", 3) == mint(row.procedure_id, "en", 3)


def test_different_seeds_give_a_different_instance_somewhere(mintable: list[Row]) -> None:
    assert any(mint(r.procedure_id, "en", 1) != mint(r.procedure_id, "en", 2) for r in mintable)


def test_a_row_mints_the_same_whatever_was_minted_before_it(mintable: list[Row]) -> None:
    alone = {r.procedure_id: mint(r.procedure_id, "en", 5) for r in mintable}
    # Mint in the reverse order, disturbing the global generator between draws.
    for row in reversed(mintable):
        random.seed(row.procedure_id)
        for other in mintable:
            if other != row:
                mint(other.procedure_id, "en", 5)
        assert mint(row.procedure_id, "en", 5) == alone[row.procedure_id]


def test_mintable_pool_is_the_eligible_pool_less_the_unmintable() -> None:
    pool = phase1_pool("en")
    rows, excluded = mintable_pool("en")
    moved = [e for e in excluded if e.reason.startswith("unmintable:")]
    assert {r.procedure_id for r in rows} | {e.procedure_id for e in moved} == {
        r.procedure_id for r in pool.eligible
    }
    assert [e for e in excluded if not e.reason.startswith("unmintable:")] == pool.excluded
    for exclusion in moved:
        with pytest.raises(Unmintable):
            mint(exclusion.procedure_id, "en", 0)


@pytest.mark.parametrize("seed", SEEDS)
def test_every_minted_instance_is_renderable_and_checkable(mintable: list[Row], seed: int) -> None:
    for row in mintable:
        pid = row.procedure_id
        instance = mint(pid, "en", seed)
        assert instance.origin == "minted"
        assert instance.seed == seed
        assert set(instance.params) == _placeholders(pid), pid
        json.dumps(instance.params)
        hint = render_hint(pid, "en", instance.params)
        assert "{" not in hint and "}" not in hint, (pid, hint)
        try:
            denckring.check(pid, "", lang="en", **instance.params)
        except InvalidParams as error:  # pragma: no cover - the failure message is the point
            pytest.fail(f"{pid} rejects minted params {instance.params}: {error}")


def test_every_hand_sampler_is_used_by_a_mintable_row(mintable: list[Row]) -> None:
    placeholders_by_row = {r.procedure_id: _placeholders(r.procedure_id) for r in mintable}
    for pid, param in mint_module.SAMPLERS:
        assert param in placeholders_by_row.get(pid, set()), (pid, param)


def _misfits(pid: str, param: str, sampler: mint_module.Sampler) -> list[str]:
    """Why a sampler does not fit its row: missing slot, or a draw the row's model rejects."""
    procedure = get(pid)
    if param not in procedure.params_schema().get("properties", {}):
        return [f"{param} is not a parameter of {pid}"]
    if param not in _placeholders(pid):
        return [f"{param} is not a placeholder of {pid}'s en hint"]
    base = mint(pid, "en", 0).params
    problems = []
    for draw in range(50):
        value = sampler(random.Random(draw), "en")
        try:
            render_hint(pid, "en", {**base, param: value})
        except InvalidParams as error:
            problems.append(f"draw {value!r}: {error}")
    return problems


def test_every_sampler_fits_its_row_and_its_draws_validate() -> None:
    for (pid, param), sampler in mint_module.SAMPLERS.items():
        assert _misfits(pid, param, sampler) == [], (pid, param)


def test_the_fit_check_rejects_a_letter_drawn_for_an_integer() -> None:
    pid, param = next(iter(mint_module.INT_RANGES))
    letter = mint_module.SAMPLERS[next(k for k in mint_module.SAMPLERS if k[1] == "forbidden")]
    assert _misfits(pid, param, letter)


def _integer_schema(pid: str, param: str) -> dict[str, Any]:
    prop = get(pid).params_schema()["properties"][param]
    for option in [prop, *prop.get("anyOf", [])]:
        if option.get("type") == "integer":
            return {**option, "default": prop.get("default")}
    raise AssertionError(f"{pid}.{param} is not an integer parameter")


@pytest.mark.parametrize(("pid", "param"), sorted(mint_module.INT_RANGES))
def test_integer_range_respects_the_schema_and_contains_the_default(pid: str, param: str) -> None:
    low, high = mint_module.INT_RANGES[(pid, param)]
    schema = _integer_schema(pid, param)
    assert low <= high
    if "minimum" in schema:
        assert low >= schema["minimum"]
    if "exclusiveMinimum" in schema:
        assert low > schema["exclusiveMinimum"]
    if "maximum" in schema:
        assert high <= schema["maximum"]
    if "exclusiveMaximum" in schema:
        assert high < schema["exclusiveMaximum"]
    if schema["default"] is not None:
        assert low <= schema["default"] <= high


def test_every_integer_sampler_draws_from_a_declared_range() -> None:
    for pid, param in mint_module.SAMPLERS:
        prop = get(pid).params_schema()["properties"][param]
        kinds = {prop.get("type")} | {o.get("type") for o in prop.get("anyOf", [])}
        if "integer" in kinds:
            assert (pid, param) in mint_module.INT_RANGES, (pid, param)


def test_a_placeholder_without_sampler_or_drawable_schema_is_excluded_as_unmintable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before, _ = mintable_pool("en")
    hand_sampled = [
        (r.procedure_id, name)
        for r in before
        for name in sorted(_placeholders(r.procedure_id))
        if (r.procedure_id, name) in mint_module.SAMPLERS
    ]
    assert hand_sampled, "no hand-sampled row to take the sampler away from"
    monkeypatch.setattr(mint_module, "SAMPLERS", {})
    rows, excluded = mintable_pool("en")
    kept = {r.procedure_id for r in rows}
    reasons = {e.procedure_id: e.reason for e in excluded}
    for pid, _ in hand_sampled:
        assert pid not in kept
        assert reasons[pid].startswith("unmintable: ")
        with pytest.raises(Unmintable) as caught:
            mint(pid, "en", 0)
        assert caught.value.param in reasons[pid]
        assert caught.value.param in _placeholders(pid)


def test_a_forbidden_letter_is_drawn_from_the_whole_alphabet() -> None:
    # Rows whose forbidden parameter defaults to one letter ask for a letter, not a word;
    # rows needing an unstated required value (a source text) are unmintable anyway (R18).
    letter_rows = [
        r.procedure_id
        for r in phase1_pool("en").eligible
        if "forbidden" in _placeholders(r.procedure_id)
        and len(str(get(r.procedure_id).params_model().model_fields["forbidden"].default)) == 1
        and set(get(r.procedure_id).params_schema().get("required", ()))
        <= _placeholders(r.procedure_id)
    ]
    assert letter_rows
    for pid in letter_rows:
        drawn = {mint(pid, "en", seed).params["forbidden"] for seed in range(400)}
        assert drawn == set("abcdefghijklmnopqrstuvwxyz"), pid


def test_fixture_instances_carry_full_case_params_and_reproduce_the_verdict() -> None:
    cases = met_cases("en")
    checked = 0
    for row in phase1_pool("en").eligible:
        instances = from_fixture(row.procedure_id, "en")
        texts = [c for c in cases if c.procedure == row.procedure_id and c.satisfied]
        renderable = [
            c
            for c in texts
            if from_fixture_renders(row.procedure_id, c.params)
            and not _unstated_non_defaults(row.procedure_id, c.params)
        ]
        assert len(instances) == len(renderable)
        for instance, case in zip(instances, renderable, strict=True):
            assert instance == Instance(
                procedure_id=row.procedure_id,
                lang="en",
                params=case.params,
                seed=None,
                origin="fixture",
            )
            report = denckring.check(row.procedure_id, case.text, lang="en", **instance.params)
            assert report.satisfied, (row.procedure_id, case.name)
            checked += 1
    assert checked


def test_word_source_names_the_lexicon_digest_not_a_release() -> None:
    digest = pack_provenance("en").digests["graded_words"]
    source = word_source("en")
    assert source.startswith(f"graded_words:sha256={digest}:")
    assert "==" not in source


def test_word_source_moves_with_the_lexicon(monkeypatch: pytest.MonkeyPatch) -> None:
    before = word_source("en")
    real = pack_provenance

    def other(lang: Lang) -> Any:
        prov = real(lang)
        return prov.model_copy(update={"digests": {**prov.digests, "graded_words": "0" * 64}})

    monkeypatch.setattr(mint_module, "pack_provenance", other)
    assert word_source("en") != before


def test_a_lexicon_without_a_digest_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """No `graded_words` digest: the word source names nothing, so it refuses, naming the
    language and R184, not a bare `KeyError` (final review M1)."""
    real = pack_provenance

    def bare(lang: Lang) -> Any:
        prov = real(lang)
        digests = {k: v for k, v in prov.digests.items() if k != "graded_words"}
        return prov.model_copy(update={"digests": digests})

    monkeypatch.setattr(mint_module, "pack_provenance", bare)
    with pytest.raises(NoLexiconDigest, match=r"'en'.*R184"):
        word_source("en")


def test_a_minted_run_without_a_lexicon_digest_refuses_before_any_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from typer.testing import CliRunner

    from denckring_bench.cli import app

    real = pack_provenance

    def bare(lang: Lang) -> Any:
        prov = real(lang)
        digests = {k: v for k, v in prov.digests.items() if k != "graded_words"}
        return prov.model_copy(update={"digests": digests})

    monkeypatch.setattr(mint_module, "pack_provenance", bare)
    out = tmp_path / "run.json"
    result = CliRunner().invoke(
        app, ["run", "--fake", "--seed", "1", "--n", "1", "--out", str(out)]
    )
    assert isinstance(result.exception, NoLexiconDigest)
    assert not out.exists() and not out.with_name(out.name + ".jsonl").exists()


def from_fixture_renders(procedure_id: str, params: dict[str, Any]) -> bool:
    """A case is renderable when every placeholder of the row's hint is set (not None)."""
    return all(params.get(name) is not None for name in _placeholders(procedure_id))


def _unstated_non_defaults(procedure_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Params the hint does not state whose validated value is not the field's default."""
    model = get(procedure_id).params_model()
    validated = model.model_validate(params)
    stated = _placeholders(procedure_id)
    return {
        name: getattr(validated, name)
        for name, field in model.model_fields.items()
        if name not in stated
        and getattr(validated, name) != field.get_default(call_default_factory=True)
    }


def test_every_fixture_instance_leaves_unstated_params_at_their_defaults() -> None:
    # Ruling R28: the prompt states only the placeholders, so the checker must grade nothing
    # else; a golden case that tightens an unstated switch would grade a stricter task.
    total = 0
    for row in phase1_pool("en").eligible:
        for instance in from_fixture(row.procedure_id, "en"):
            assert not _unstated_non_defaults(row.procedure_id, instance.params), instance
            total += 1
    assert total


def test_the_perfect_pangram_case_is_not_a_fixture_instance() -> None:
    assert all(not i.params.get("perfect") for i in from_fixture("pangram", "en"))
    assert from_fixture("pangram", "en"), "the plain pangram case should remain"


def test_every_fixture_instance_renders() -> None:
    total = 0
    for row in mintable_pool("en")[0]:
        for instance in from_fixture(row.procedure_id, "en"):
            render_prompt(instance)
            total += 1
    assert total


def test_cases_with_an_unset_placeholder_yield_no_fixture_instance() -> None:
    # snowball's checker infers `start` from the text, so no golden case sets it.
    assert from_fixture("snowball", "en") == []


def test_fixture_instances_are_built_once_per_language(monkeypatch: pytest.MonkeyPatch) -> None:
    from_fixture("lipogram", "en")  # warm the cache

    def boom(lang: str) -> None:
        raise AssertionError("met_cases rebuilt")

    monkeypatch.setattr(mint_module, "met_cases", boom)
    assert from_fixture("lipogram", "en") == from_fixture("lipogram", "en")
