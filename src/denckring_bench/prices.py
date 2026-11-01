"""Token prices and the cost of a run (spec D15, ruling R176).

`data/prices.toml` is a versioned table of USD per million tokens. Cost is computed at report
time from the recorded tokens at the price valid on the run's `started_at`, and is never stored in
a result, so a corrected price corrects every report. Output tokens already include thinking on
every backend, so thinking is billed once, as output.
"""

import tomllib
from collections.abc import Iterable
from datetime import date, datetime

from pydantic import BaseModel, ConfigDict

from denckring_bench.manifest import InstanceRecord, RunResult
from denckring_bench.models import Completion
from denckring_bench.templates import data_dir

#: Backends whose runs cost nothing to report (local, no model at all, or answers made outside
#: the bench, R204).
UNPRICED_BACKENDS: frozenset[str] = frozenset({"ollama", "fake", "answers"})


#: Backends whose recorded `input_tokens` already counts the cached tokens (OpenAI
#: `usage.input_tokens` with `input_tokens_details.cached_tokens`; Gemini `promptTokenCount`
#: with `cachedContentTokenCount`). Anthropic's `usage.input_tokens` excludes
#: `cache_read_input_tokens` and `cache_creation_input_tokens`, which are billed beside it.
INPUT_INCLUDES_CACHE: frozenset[str] = frozenset({"openai", "gemini"})


class Price(BaseModel):
    """One entry: USD per million tokens from `since` for a backend's model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: str
    model: str
    since: date
    input: float
    output: float
    #: Omitted when the provider charges no such kind.
    cache_read: float | None = None
    cache_write: float | None = None
    source: str


class PriceTable(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    price_entries: tuple[Price, ...]

    def price(self, backend: str, model: str, on: date) -> Price | None:
        """The latest entry with `since <= on` whose model is `model` or `model` less a dated
        snapshot suffix (`entry.model + "-"` is a prefix); the longest such entry name wins."""
        fits = [
            p
            for p in self.price_entries
            if p.backend == backend
            and p.since <= on
            and (model == p.model or model.startswith(p.model + "-"))
        ]
        if not fits:
            return None
        return max(fits, key=lambda p: (len(p.model), p.since))


def load() -> PriceTable:
    raw = tomllib.loads(data_dir().joinpath("prices.toml").read_text(encoding="utf-8"))
    return PriceTable(version=raw["version"], price_entries=tuple(Price(**p) for p in raw["price"]))


def cost(completions: Iterable[Completion], price: Price) -> float:
    """USD for `completions`: input at `input` (less the cache tokens where the backend's input
    count includes them, `INPUT_INCLUDES_CACHE`; else in full), cache reads and writes at their
    own rate (free where the entry has none), output (thinking included) at `output`."""
    includes = price.backend in INPUT_INCLUDES_CACHE
    total = 0.0
    for c in completions:
        read = c.cache_read_tokens or 0
        write = c.cache_write_tokens or 0
        total += (c.input_tokens - (read + write if includes else 0)) * price.input
        total += read * (price.cache_read or 0.0)
        total += write * (price.cache_write or 0.0)
        total += c.output_tokens * price.output
    return total / 1_000_000


def record_completions(record: InstanceRecord) -> list[Completion]:
    """Every billed call of a record: the first answer, each repair and each later turn."""
    found = [record.completion]
    found += [a.completion for a in record.repairs]
    found += [t.completion for t in record.later_turns or []]
    return [c for c in found if c is not None]


def run_cost(result: RunResult, table: PriceTable) -> float | None:
    """A run's cost at the price valid on its `started_at`; `None` for a backend with no cost
    (Ollama) or a model with no price."""
    backend = result.manifest.backend.name if result.manifest.backend else "unknown"
    if backend in UNPRICED_BACKENDS:
        return None
    on = datetime.fromisoformat(result.manifest.started_at).date()
    price = table.price(backend, result.manifest.model_id, on)
    if price is None:
        return None
    return cost((c for r in result.records for c in record_completions(r)), price)
