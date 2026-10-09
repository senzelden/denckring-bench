"""The run protocol (spec D14, rulings R159-R160).

`data/protocol.toml` names what every model is run at: one thinking-plus-answer token budget,
Anthropic's effort, and Ollama's `think` for a model that can think. `departures` reads a run's
recorded settings and says how they differ from it, so a result made at other settings is
labelled rather than silently compared.
"""

import tomllib

from pydantic import BaseModel, ConfigDict

from denckring_bench.manifest import Manifest
from denckring_bench.templates import MalformedTemplateFile, data_dir

#: The shipped protocol's version (`data/protocol.toml`); a test pins it.
PROTOCOL_VERSION = "1"

#: Tokens `--num-ctx` must hold beyond `--max-tokens`: the prompt, and a repair chain's earlier
#: turns and feedback. A context that could fill anyway fails that call (`OllamaModel`).
PROMPT_RESERVE = 1024


class Protocol(BaseModel):
    """One version of the run protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    max_tokens: int
    anthropic_effort: str
    ollama_think: bool


def load() -> Protocol:
    """The shipped protocol, read from `data/protocol.toml`."""
    text = data_dir().joinpath("protocol.toml").read_text(encoding="utf-8")
    try:
        return Protocol.model_validate(tomllib.loads(text))
    except ValueError as error:
        raise MalformedTemplateFile(f"protocol.toml: {error}") from error


def departures(manifest: Manifest, chosen: Protocol | None = None) -> tuple[str, ...]:
    """How `manifest`'s recorded settings differ from the protocol (R160); empty when the run
    complies. Read from fields every run has recorded, so a run made before the protocol is
    judged by what it ran at. A fake run complies on its sampling alone."""
    p = chosen or load()
    found: list[str] = []
    budget = manifest.sampling.max_tokens
    if budget != p.max_tokens:
        found.append(f"max_tokens {budget}, not {p.max_tokens}")
    backend = manifest.backend
    if backend is None:
        return tuple(found)
    if backend.name == "anthropic" and manifest.sampling.effort != p.anthropic_effort:
        found.append(f"effort {manifest.sampling.effort}, not {p.anthropic_effort}")
    info = backend.ollama
    if backend.name == "ollama" and info is not None:
        if p.ollama_think and "thinking" in info.capabilities and info.think is not True:
            found.append("think off, not on")
        floor = budget + PROMPT_RESERVE
        if info.num_ctx < floor:
            found.append(f"num_ctx {info.num_ctx}, below {floor}")
    return tuple(found)
