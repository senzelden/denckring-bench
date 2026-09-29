import re

import pytest
from denckring import prompt_hint

from denckring_bench.mint import Instance, mint, mintable_pool
from denckring_bench.prompts import PROMPT_TEMPLATE_VERSION, render_prompt

FENCE = (
    "Write only the text itself. Put it inside a single fenced code block (```), "
    "with nothing else inside the block."
)


def _pool_instances() -> list[Instance]:
    rows, _ = mintable_pool("en")
    return [mint(row.procedure_id, "en", seed) for row in rows for seed in (0, 7)]


def test_version_is_a_string() -> None:
    assert PROMPT_TEMPLATE_VERSION == "1"


@pytest.mark.parametrize("instance", _pool_instances(), ids=lambda i: f"{i.procedure_id}-{i.seed}")
def test_prompt_carries_rendered_hint_and_fence_instruction(instance: Instance) -> None:
    hint = prompt_hint(instance.procedure_id, lang=instance.lang, **instance.params)
    prompt = render_prompt(instance)
    assert prompt == f"{hint}\n\n{FENCE}"
    assert not re.search(r"\{[A-Za-z_]\w*\}", prompt)


def test_non_default_parameter_is_visible() -> None:
    instance = Instance(
        procedure_id="lipogram", lang="en", params={"forbidden": "q"}, seed=None, origin="minted"
    )
    assert "q" in render_prompt(instance)


def test_deterministic() -> None:
    instance = mint("lipogram", "en", seed=3)
    assert render_prompt(instance) == render_prompt(instance)


def test_unsupported_language_raises() -> None:
    instance = Instance(procedure_id="lipogram", lang="de", params={}, seed=None, origin="minted")
    with pytest.raises(ValueError, match="de"):
        render_prompt(instance)
