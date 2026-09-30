"""Tiers and the Phase 1 eligibility pool (spec D3, D4)."""

from typing import Literal

from denckring.core.protocol import Lang, Meta
from denckring.core.registry import all_procedures
from denckring.eval.harness import GoldenCase, golden_cases, unmet_requirements
from denckring.lang import get_pack
from pydantic import BaseModel, ConfigDict

from denckring_bench.templates import template

Tier = Literal["A", "B"]


def _is_prosodic(requirement: str) -> bool:
    return requirement in ("stress", "phonemes") or requirement.startswith("syllables")


def tier(meta: Meta) -> Tier:
    """B (prosodic) if the checker needs stress, phonemes or syllable counts, else A."""
    return "B" if any(_is_prosodic(r) for r in meta.requires) else "A"


class Row(BaseModel):
    model_config = ConfigDict(frozen=True)

    procedure_id: str
    family: str
    #: A satisfied external golden case exists in the pool's language (spec D4).
    external_proof: bool


class Exclusion(BaseModel):
    model_config = ConfigDict(frozen=True)

    procedure_id: str
    #: `<code>: <human text>`; the code is stable.
    reason: str


class Pool(BaseModel):
    eligible: list[Row]
    excluded: list[Exclusion]


def met_cases(lang: Lang = "en") -> list[GoldenCase]:
    """The golden cases in `lang` whose own `requires` the installed pack meets.

    A case whose requirements the pack cannot meet is no existence proof (D4), and its
    recorded verdict need not reproduce here.
    """
    pack = get_pack(lang)
    return [c for c in golden_cases() if c.lang == lang and not unmet_requirements(c, pack)]


def phase1_pool(lang: Lang = "en") -> Pool:
    """Partition every registered procedure into eligible rows and exclusions."""
    capabilities = get_pack(lang).capabilities
    cases = met_cases(lang)
    eligible: list[Row] = []
    excluded: list[Exclusion] = []
    for pid, proc in sorted(all_procedures().items()):
        meta = proc.meta
        own = [c for c in cases if c.procedure == pid]
        missing = sorted(set(meta.requires) - capabilities)
        reason: str | None = None
        if tier(meta) != "A":
            reason = "tier_b: prosodic requirement"
        elif lang not in meta.languages:
            reason = f"language: not offered in {lang}"
        elif template(pid, lang) is None:
            reason = f"no_prompt_hint: no {lang} prompt hint"
        elif not any(c.satisfied for c in own):
            reason = "no_satisfied_case: no satisfied golden case"
        elif missing:
            reason = f"missing_capability: pack lacks {', '.join(missing)}"
        if reason is not None:
            excluded.append(Exclusion(procedure_id=pid, reason=reason))
            continue
        proof = any(c.provenance == "external" and c.satisfied for c in own)
        eligible.append(Row(procedure_id=pid, family=str(meta.family), external_proof=proof))
    eligible.sort(key=lambda r: (not r.external_proof, r.procedure_id))
    return Pool(eligible=eligible, excluded=excluded)
