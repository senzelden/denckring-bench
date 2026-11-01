"""The run protocols (spec D14, D15; rulings R159-R160, R169).

`data/protocol.toml` keeps every version. Protocol 1 names what every model is run at: one
thinking-plus-answer token budget, Anthropic's effort, and Ollama's `think` for a model that can
think. Protocol 2 keeps the budget and makes the reasoning level a recorded parameter.
`departures` reads a run's recorded settings and says how they differ from a version, so a result
made at other settings is labelled rather than silently compared. A version that names
per-backend settings (protocol 1) covers only the backends it names.
"""

import tomllib
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from denckring_bench.manifest import Manifest
from denckring_bench.reasoning import level_of
from denckring_bench.templates import MalformedTemplateFile, data_dir

#: Tokens `--num-ctx` must hold beyond `--max-tokens`: the prompt, and a repair chain's earlier
#: turns and feedback. A context that could fill anyway fails that call (`OllamaModel`).
PROMPT_RESERVE = 1024


class Protocol(BaseModel):
    """One version of the run protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    max_tokens: int
    #: Protocol 1 only: Anthropic's effort.
    anthropic_effort: str | None = None
    #: Protocol 1 only: Ollama's `think` for a model that reports the thinking capability.
    ollama_think: bool | None = None
    #: Protocol 2: the reasoning level is a recorded parameter (R167, R169).
    reasoning: Literal["recorded"] | None = None


def _versions() -> dict[str, Any]:
    text = data_dir().joinpath("protocol.toml").read_text(encoding="utf-8")
    try:
        table = tomllib.loads(text)["versions"]
    except (ValueError, KeyError) as error:
        raise MalformedTemplateFile(f"protocol.toml: {error}") from error
    return dict(table)


def versions() -> tuple[str, ...]:
    """Every protocol version, oldest first (the file's order)."""
    return tuple(_versions())


def load(version: str | None = None) -> Protocol:
    """A protocol read from `data/protocol.toml`: `version`, or the newest when `None`."""
    table = _versions()
    key = version if version is not None else next(reversed(table))
    if key not in table:
        raise MalformedTemplateFile(
            f"protocol.toml: no protocol version {key!r}; known: {', '.join(table)}"
        )
    try:
        return Protocol.model_validate({**table[key], "version": key})
    except ValueError as error:
        raise MalformedTemplateFile(f"protocol.toml: {error}") from error


#: The newest protocol's version (`data/protocol.toml`); a test pins it.
PROTOCOL_VERSION = versions()[-1]


def departures(manifest: Manifest, chosen: Protocol | None = None) -> tuple[str, ...]:
    """How `manifest`'s recorded settings differ from the protocol (R160), the newest unless
    `chosen`; empty when the run complies. Read from fields every run has recorded, so a run made
    before the protocol is judged by what it ran at. A fake run complies on its sampling alone;
    an `answers` run (`score`, R204) never complies."""
    p = chosen or load()
    found: list[str] = []
    budget = manifest.sampling.max_tokens
    if budget != p.max_tokens:
        found.append(f"max_tokens {budget}, not {p.max_tokens}")
    backend = manifest.backend
    if backend is None:
        return tuple(found)
    if backend.name == "answers":
        # R204: `score` graded answers made outside the bench, at settings it never saw.
        found.append("answers scored from outside: the bench did not make the calls")
    named = {
        name
        for name, setting in (("anthropic", p.anthropic_effort), ("ollama", p.ollama_think))
        if setting is not None
    }
    if named and backend.name not in named | {"fake"}:
        # A protocol that names per-backend settings (protocol 1) says nothing of another
        # backend's, so a run there is not at its settings (final review).
        found.append(f"backend {backend.name} not in protocol {p.version}")
    if p.reasoning == "recorded" and backend.name != "fake" and level_of(manifest) is None:
        found.append("no reasoning level")
    if (
        p.anthropic_effort is not None
        and backend.name == "anthropic"
        and manifest.sampling.effort != p.anthropic_effort
    ):
        found.append(f"effort {manifest.sampling.effort}, not {p.anthropic_effort}")
    info = backend.ollama
    if backend.name == "ollama" and info is not None:
        if p.ollama_think and "thinking" in info.capabilities and info.think in (False, None):
            # A level name (gpt-oss, R167) is think on.
            found.append("think off, not on")
        floor = budget + PROMPT_RESERVE
        if info.num_ctx < floor:
            found.append(f"num_ctx {info.num_ctx}, below {floor}")
    return tuple(found)
