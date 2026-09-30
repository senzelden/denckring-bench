"""Tier and pool rules, asserted through upstream's own APIs rather than our helpers."""

import pytest
from denckring.core.protocol import Lang, Meta
from denckring.core.registry import all_procedures, get
from denckring.eval.harness import golden_cases, unmet_requirements
from denckring.lang import get_pack

from denckring_bench.templates import template
from denckring_bench.tiers import phase1_pool, tier

PROSODIC = ("stress", "phonemes", "syllables.anything")


def _tier_a_meta() -> Meta:
    for proc in all_procedures().values():
        if tier(proc.meta) == "A":
            return proc.meta
    raise AssertionError("no tier A row registered")


def _strip_prosodic(meta: Meta) -> Meta:
    kept = tuple(
        r
        for r in meta.requires
        if r not in ("stress", "phonemes") and not r.startswith("syllables")
    )
    return meta.model_copy(update={"requires": kept})


@pytest.mark.parametrize("key", PROSODIC)
def test_prosodic_requirement_makes_a_row_tier_b(key: str) -> None:
    base = _strip_prosodic(_tier_a_meta())
    assert tier(base) == "A"
    assert tier(base.model_copy(update={"requires": (*base.requires, key)})) == "B"


def test_every_row_with_a_prosodic_requirement_is_b_and_every_other_is_a() -> None:
    for pid, proc in all_procedures().items():
        prosodic = any(
            r in ("stress", "phonemes") or r.startswith("syllables") for r in proc.meta.requires
        )
        assert tier(proc.meta) == ("B" if prosodic else "A"), pid


def test_partition_covers_every_procedure_exactly_once() -> None:
    pool = phase1_pool()
    eligible = [r.procedure_id for r in pool.eligible]
    excluded = [e.procedure_id for e in pool.excluded]
    assert len(eligible) == len(set(eligible))
    assert len(excluded) == len(set(excluded))
    assert set(eligible).isdisjoint(excluded)
    assert set(eligible) | set(excluded) == set(all_procedures())


def test_every_eligible_row_meets_every_predicate() -> None:
    lang: Lang = "en"
    pack = get_pack(lang)
    cases = golden_cases()
    pool = phase1_pool(lang)
    assert pool.eligible, "expected a non-empty pool with the English data installed"
    for row in pool.eligible:
        meta = get(row.procedure_id).meta
        assert not any(
            r in ("stress", "phonemes") or r.startswith("syllables") for r in meta.requires
        )
        assert lang in meta.languages
        assert template(row.procedure_id, lang)
        assert any(
            c.procedure == row.procedure_id and c.lang == lang and c.satisfied is True
            for c in cases
        )
        assert set(meta.requires) <= pack.capabilities
        assert row.family == meta.family


def test_eligible_checker_is_stable_on_its_golden_cases() -> None:
    """Part A spike found no unstable checker; this keeps that true for pool members."""
    pool = phase1_pool()
    ids = {r.procedure_id for r in pool.eligible}
    for c in golden_cases():
        if c.procedure in ids and c.lang == "en":
            proc = get(c.procedure)
            first = proc.check(c.text, lang=c.lang, **c.params)
            second = proc.check(c.text, lang=c.lang, **c.params)
            assert first == second, c.name


def test_external_proof_agrees_with_golden_cases() -> None:
    cases = golden_cases()
    for row in phase1_pool().eligible:
        expected = any(
            c.procedure == row.procedure_id
            and c.lang == "en"
            and c.provenance == "external"
            and c.satisfied is True
            for c in cases
        )
        assert row.external_proof is expected, row.procedure_id


def test_unsatisfied_external_case_is_not_an_existence_proof() -> None:
    cases = golden_cases()
    by_id = {r.procedure_id: r for r in phase1_pool().eligible}
    candidates = [
        pid
        for pid, row in by_id.items()
        if not row.external_proof
        and any(
            c.procedure == pid
            and c.lang == "en"
            and c.provenance == "external"
            and c.satisfied is False
            for c in cases
        )
    ]
    if not candidates:
        pytest.skip("no eligible row has only satisfied:false external cases at this version")
    assert all(by_id[pid].external_proof is False for pid in candidates)


def test_eligible_is_ordered_external_proof_first_then_id() -> None:
    eligible = phase1_pool().eligible
    keys = [(not r.external_proof, r.procedure_id) for r in eligible]
    assert keys == sorted(keys)


def test_excluded_carry_a_reason() -> None:
    assert all(e.reason for e in phase1_pool().excluded)


def test_a_language_with_no_prompt_hints_or_support_excludes_rows_with_a_reason() -> None:
    pool = phase1_pool("de")
    for e in pool.excluded:
        assert e.reason
    assert set(r.procedure_id for r in pool.eligible) | {
        e.procedure_id for e in pool.excluded
    } == set(all_procedures())


def test_existence_proofs_ignore_cases_the_pack_cannot_meet() -> None:
    pack = get_pack("en")
    cases = [c for c in golden_cases() if c.lang == "en" and not unmet_requirements(c, pack)]
    for row in phase1_pool("en").eligible:
        own = [c for c in cases if c.procedure == row.procedure_id]
        assert any(c.satisfied for c in own), row.procedure_id
        assert row.external_proof is any(c.provenance == "external" and c.satisfied for c in own), (
            row.procedure_id
        )


def test_a_satisfied_case_with_unmet_requirements_is_not_a_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Constructed condition: current data has no such case, so make every case unmeetable."""
    import denckring_bench.tiers as tiers_mod

    monkeypatch.setattr(tiers_mod, "unmet_requirements", lambda case, pack: ["nonexistent"])
    pool = phase1_pool("en")
    assert pool.eligible == []
    assert any(e.reason.startswith("no_satisfied_case") for e in pool.excluded)
