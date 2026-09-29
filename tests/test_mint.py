"""Minting rules (spec D2), asserted through upstream's own renderer and checker."""

import json
import random
from importlib.metadata import version

import denckring
import pytest
from denckring.core.errors import InvalidParams
from denckring.core.hints import placeholders
from denckring.core.registry import get

from denckring_bench import mint as mint_module
from denckring_bench.mint import (
    Instance,
    Unmintable,
    from_fixture,
    mint,
    mintable_pool,
    word_source,
)
from denckring_bench.tiers import Row, met_cases, phase1_pool

SEEDS = (0, 1, 2, 7, 1234)


@pytest.fixture(scope="module")
def mintable() -> list[Row]:
    rows, _ = mintable_pool("en")
    return rows


def _placeholders(pid: str) -> set[str]:
    return set(placeholders(get(pid).meta.prompt_hints["en"]))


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
        hint = denckring.prompt_hint(pid, lang="en", **instance.params)
        assert "{" not in hint and "}" not in hint, (pid, hint)
        try:
            denckring.check(pid, "", lang="en", **instance.params)
        except InvalidParams as error:  # pragma: no cover - the failure message is the point
            pytest.fail(f"{pid} rejects minted params {instance.params}: {error}")


def test_every_hand_sampler_is_used_by_a_mintable_row(mintable: list[Row]) -> None:
    placeholders_by_row = {r.procedure_id: _placeholders(r.procedure_id) for r in mintable}
    for pid, param in mint_module.ROW_SAMPLERS:
        assert param in placeholders_by_row.get(pid, set()), (pid, param)
    used = set().union(*placeholders_by_row.values())
    for param in mint_module.PARAM_SAMPLERS:
        assert param in used, param


def test_a_placeholder_without_sampler_or_drawable_schema_is_excluded_as_unmintable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before, _ = mintable_pool("en")
    hand_sampled = [
        (r.procedure_id, name)
        for r in before
        for name in sorted(_placeholders(r.procedure_id))
        if (r.procedure_id, name) in mint_module.ROW_SAMPLERS or name in mint_module.PARAM_SAMPLERS
    ]
    assert hand_sampled, "no hand-sampled row to take the sampler away from"
    monkeypatch.setattr(mint_module, "ROW_SAMPLERS", {})
    monkeypatch.setattr(mint_module, "PARAM_SAMPLERS", {})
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
        assert len(instances) == len(texts)
        for instance, case in zip(instances, texts, strict=True):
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


def test_word_source_names_the_pinned_lexicon_version() -> None:
    assert f"denckring-en-data=={version('denckring-en-data')}" in word_source("en")
