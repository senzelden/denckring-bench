"""The golden fake model: an offline stand-in that answers with each instance's golden text.

It exists so the whole pipeline (render, complete, extract, check, aggregate) can be run end to
end for free, and so a fixture run has a known outcome: every golden text passes its own checker.
"""

from denckring_bench.mint import Instance
from denckring_bench.models import FakeModel
from denckring_bench.prompts import render_prompt
from denckring_bench.tiers import met_cases

#: What a minted instance (no golden text) gets: well formed, but expected to fail its checker.
PLACEHOLDER = "```\nA plain little text.\n```"

#: Every third answer (the 3rd, 6th, ...) is wrapped in commentary, so a run exercises
#: extraction of a fence with prose around it.
COMMENTARY_EVERY = 3


def _golden_text(instance: Instance) -> str | None:
    for case in met_cases(instance.lang):
        if (
            case.procedure == instance.procedure_id
            and case.satisfied
            and dict(case.params) == instance.params
        ):
            return case.text
    return None


def golden_fake(instances: list[Instance]) -> FakeModel:
    """A `FakeModel` that answers each instance's prompt with its golden text in a fence.

    Instances without a golden text (minted ones) get `PLACEHOLDER`. A prompt that is not one
    of `instances` raises `KeyError`, as any `FakeModel` mapping miss does.
    """
    responses: dict[str, str] = {}
    for index, instance in enumerate(instances, start=1):
        text = _golden_text(instance) if instance.origin == "fixture" else None
        answer = PLACEHOLDER if text is None else f"```\n{text}\n```"
        if index % COMMENTARY_EVERY == 0:
            answer = f"Here is my attempt:\n\n{answer}\n\nI hope that fits the brief."
        responses[render_prompt(instance)] = answer
    return FakeModel(responses, id="golden-fake")
