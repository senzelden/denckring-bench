import re

import pytest
from denckring import prompt_hint

from denckring_bench.mint import Instance, mint, mintable_pool
from denckring_bench.prompts import _FENCE_INSTRUCTION, PROMPT_TEMPLATE_VERSION, render_prompt

#: The module's own wrapper text, so the pin below fires when it changes.
FENCE = _FENCE_INSTRUCTION["en"]


def _pool_instances() -> list[Instance]:
    rows, _ = mintable_pool("en")
    return [mint(row.procedure_id, "en", seed) for row in rows for seed in (0, 7)]


def test_wrapper_text_is_pinned_to_the_template_version() -> None:
    assert (PROMPT_TEMPLATE_VERSION, _FENCE_INSTRUCTION) == (
        "1",
        {
            "en": "Write only the text itself. Put it inside a single fenced code block (```), "
            "with nothing else inside the block."
        },
    ), "wrapper text changed: bump PROMPT_TEMPLATE_VERSION and update this pin"


def test_wrapper_asks_for_exactly_one_fenced_block() -> None:
    assert "```" in FENCE
    assert "single" in FENCE


@pytest.mark.parametrize("instance", _pool_instances(), ids=lambda i: f"{i.procedure_id}-{i.seed}")
def test_prompt_carries_rendered_hint_and_fence_instruction(instance: Instance) -> None:
    hint = prompt_hint(instance.procedure_id, lang=instance.lang, **instance.params)
    prompt = render_prompt(instance)
    assert prompt.startswith(hint)
    assert prompt.endswith(FENCE)
    assert not re.search(r"\{[A-Za-z_]\w*\}", prompt)


def test_non_default_parameter_is_visible() -> None:
    instance = Instance(
        procedure_id="lipogram", lang="en", params={"forbidden": "q"}, seed=None, origin="minted"
    )
    prompt = render_prompt(instance)
    assert prompt_hint("lipogram", lang="en", forbidden="q") in prompt
    other = Instance(
        procedure_id="lipogram", lang="en", params={"forbidden": "e"}, seed=None, origin="minted"
    )
    assert prompt != render_prompt(other)


def test_deterministic() -> None:
    instance = mint("lipogram", "en", seed=3)
    assert render_prompt(instance) == render_prompt(instance)


def test_unsupported_language_raises() -> None:
    instance = Instance(procedure_id="lipogram", lang="de", params={}, seed=None, origin="minted")
    with pytest.raises(ValueError, match="'de'"):
        render_prompt(instance)
