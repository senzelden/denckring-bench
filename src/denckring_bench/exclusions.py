"""Suites a provider refuses (spec D14, ruling R164).

`data/exclusions.toml` lists, per backend, the suite labels (`pooling.SUITE_LABELS`) that
provider's classifier refuses, each with the reason `report` prints. `run` refuses such a suite
on that backend without `--allow-excluded`, `report` names the ones a model has no result for,
and no headline set may hold one.
"""

import tomllib
from functools import cache
from typing import get_args

from denckring_bench.models import Backend
from denckring_bench.pooling import SUITE_LABELS
from denckring_bench.templates import MalformedTemplateFile, data_dir


@cache
def load() -> dict[str, dict[str, str]]:
    """Backend -> excluded suite label -> reason, in the file's order."""
    text = data_dir().joinpath("exclusions.toml").read_text(encoding="utf-8")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise MalformedTemplateFile(f"exclusions.toml: {error}") from error
    backends = get_args(Backend.model_fields["name"].annotation)
    loaded: dict[str, dict[str, str]] = {}
    for backend, labels in data.items():
        if backend not in backends:
            raise MalformedTemplateFile(f"exclusions.toml: {backend}: not a backend")
        if not isinstance(labels, dict):
            raise MalformedTemplateFile(f"exclusions.toml: {backend} must be a table")
        for label, why in labels.items():
            if label not in SUITE_LABELS:
                raise MalformedTemplateFile(f"exclusions.toml: {backend}: {label}: not a suite")
            if not isinstance(why, str) or not why.strip():
                raise MalformedTemplateFile(
                    f"exclusions.toml: {backend}: {label}: the reason is a non-empty string"
                )
        loaded[backend] = dict(labels)
    return loaded


def reason(backend: str, label: str) -> str | None:
    """Why `backend` refuses the suite `label`, or `None` if it does not."""
    return load().get(backend, {}).get(label)
