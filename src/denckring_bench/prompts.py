"""Render the prompt for a benchmark instance (spec D6).

A prompt is upstream's parameter-rendered hint plus a fixed wrapper. Nothing in the prompt path
is model-generated. The wrapper asks for exactly one fenced block because extraction takes the
text from exactly one (ruling R13).
"""

from denckring import prompt_hint
from denckring.core.protocol import Lang

from denckring_bench.mint import Instance

#: Bump whenever the wrapper text changes; recorded in the run manifest (spec D7).
PROMPT_TEMPLATE_VERSION: str = "1"

_FENCE_INSTRUCTION: dict[Lang, str] = {
    "en": (
        "Write only the text itself. Put it inside a single fenced code block (```), "
        "with nothing else inside the block."
    ),
}

#: The languages `render_prompt` can wrap, derived from the wrapper text so the two cannot drift.
PROMPT_LANGS: tuple[Lang, ...] = tuple(_FENCE_INSTRUCTION)


def render_prompt(instance: Instance) -> str:
    """The hint rendered with the instance's parameters, then the fence instruction."""
    instruction = _FENCE_INSTRUCTION.get(instance.lang)
    if instruction is None:
        raise ValueError(f"no prompt wrapper for language {instance.lang!r}")
    hint = prompt_hint(instance.procedure_id, lang=instance.lang, **instance.params)
    return f"{hint}\n\n{instruction}"
