"""One reasoning scale across backends (spec D15, R167, R168).

A run asks for a level; each backend maps it to exactly one provider setting and records what it
sent (`Backend.reasoning_sent`). A level a model does not take is refused, never replaced.
`level_of` reads a run's level, or derives it for a run made before the scale from what it
recorded.
"""

from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from denckring_bench.manifest import Manifest

Level = Literal["off", "low", "medium", "high"]
LEVELS: tuple[Level, ...] = get_args(Level)
DEFAULT: Level = "high"

#: Ollama model families whose `think` takes level names, where the server does not report them
#: (Ollama 0.24.0 reports none, R167), and each family's level for `think: true`.
OLLAMA_LEVELS: dict[str, tuple[str, ...]] = {"gptoss": ("low", "medium", "high")}
OLLAMA_DEFAULT_LEVEL: dict[str, str] = {"gptoss": "medium"}


def _as_level(name: object) -> Level | None:
    """`name` as a `Level`, or `None` when it is not one."""
    return next((level for level in LEVELS if level == name), None)


def level_of(manifest: "Manifest") -> Level | None:
    """The run's reasoning level: recorded, or derived from an older run's settings (R168);
    `None` for a run with none (a fake, an Anthropic run at the API default or above high). An
    Ollama run with no `think` was of a model without the thinking capability, which takes only
    `off`, so it derives `off`."""
    if manifest.sampling.reasoning is not None:
        return manifest.sampling.reasoning
    backend = manifest.backend
    if backend is None:
        return None
    if backend.name == "anthropic":
        return _as_level(manifest.sampling.effort)
    if backend.name == "ollama" and backend.ollama is not None:
        think, family = backend.ollama.think, backend.ollama.family
        if think is False:
            return "off"
        if think is True:
            return _as_level(OLLAMA_DEFAULT_LEVEL.get(family, "high"))
        return "off" if think is None else _as_level(think)
    return None
