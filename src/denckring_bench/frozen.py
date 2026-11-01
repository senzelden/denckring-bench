"""The frozen set (spec D19, R197, R203): the headline suites' instances of seeds 1-3, written
down.

A run mints its instances (spec D2); the frozen set is the same seeds' plans, planned with the
arguments of the headline runs and stored with the exact first prompt a run sends, so an
outside harness can answer them without re-minting. A frozen instance and its minted twin have
one `unit_key` (`pooling.instance_key`).

The set is `frozen/v<FROZEN_VERSION>/<label>.jsonl` at the repository root, one file per label
of `FROZEN_SUITES`, and a `manifest.json` (`write_set`). Each line is one `FrozenItem`
(`dump_line`), in seed and then plan order. A change that moves a frozen instance or prompt
fails the byte comparison in `tests/test_frozen.py` until a new frozen version is written; old
versions stay as they are.
"""

import hashlib
import json
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, NamedTuple, Self

from denckring import Lang
from pydantic import BaseModel, ConfigDict, model_validator

from denckring_bench.levels import Level
from denckring_bench.mint import Instance
from denckring_bench.pooling import instance_key, label_of
from denckring_bench.prompts import render_prompt
from denckring_bench.run import plan_instances, select_rows, suite_fields
from denckring_bench.templates import Ladder, Suite

__all__ = [
    "FROZEN_SEEDS",
    "FROZEN_SUITES",
    "FROZEN_VERSION",
    "FrozenItem",
    "FrozenSuite",
    "build",
    "build_all",
    "dump_line",
    "dump_manifest",
    "load",
    "manifest",
    "template_versions",
    "write_set",
]

#: The frozen set's version: a change to any frozen instance or prompt is a new version.
FROZEN_VERSION = "1"

#: The run seeds whose plans are frozen (R197).
FROZEN_SEEDS: tuple[int, ...] = (1, 2, 3)


class FrozenSuite(NamedTuple):
    """The `run` arguments a frozen label is planned with: its headline runs' (R203)."""

    suite: Suite
    ladder: Ladder
    level: Level
    n: int
    lang: Lang


def _both(suite: FrozenSuite) -> tuple[FrozenSuite, FrozenSuite]:
    return suite, suite._replace(lang="de")


_C, _C_DE = _both(FrozenSuite("constraints", "size", "hard", 1, "en"))
_L, _L_DE = _both(FrozenSuite("lipograms", "size", "easy", 9, "en"))
_LL, _LL_DE = _both(FrozenSuite("lipograms", "length", "easy", 9, "en"))
_CH, _CH_DE = _both(FrozenSuite("chronogram", "size", "easy", 18, "en"))
_V, _V_DE = _both(FrozenSuite("vigilance", "size", "easy", 6, "en"))

#: Each frozen label and its run arguments: headline "4"'s five English suites and their five
#: German twins (R197, R203). Each key is `pooling.label_of` of its arguments (a test holds it).
FROZEN_SUITES: dict[str, FrozenSuite] = {
    "constraints-hard": _C,
    "lipograms": _L,
    "lipograms-length": _LL,
    "chronogram": _CH,
    "vigilance": _V,
    "constraints-hard-de": _C_DE,
    "lipograms-de": _L_DE,
    "lipograms-length-de": _LL_DE,
    "chronogram-de": _CH_DE,
    "vigilance-de": _V_DE,
}


class FrozenItem(BaseModel):
    """One frozen instance: its unit key, label, language, run seed, place in its seed's plan
    (`index`, from 0), the instance itself and the exact first prompt a run sends for it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    unit_key: str
    label: str
    lang: Lang
    seed: int
    index: int
    instance: Instance
    prompt: str

    @model_validator(mode="after")
    def _keyed(self) -> Self:
        if self.unit_key != instance_key(self.instance):
            raise ValueError(f"unit_key {self.unit_key} is not its instance's key")
        if self.lang != self.instance.lang:
            raise ValueError(f"lang {self.lang} is not its instance's ({self.instance.lang})")
        return self


def _label_of(suite: FrozenSuite) -> str:
    return label_of(suite.suite, suite.level, None, suite.ladder, suite.lang)


def build(label: str, seed: int) -> list[FrozenItem]:
    """The frozen items of `label` for run seed `seed`, in plan order: planned as `run_command`
    plans a minted run with the label's arguments (`select_rows`, `plan_instances`), each
    prompt as `run` renders an instance's first prompt (`prompts.render_prompt`, which
    `run._chain` sends for every suite frozen here)."""
    if label not in FROZEN_SUITES:
        raise KeyError(f"{label!r} is not a frozen label; the labels are {list(FROZEN_SUITES)}")
    args = FROZEN_SUITES[label]
    rows, _ = select_rows(args.suite, args.lang, args.ladder, args.level)
    plan = plan_instances(
        rows,
        lang=args.lang,
        seed=seed,
        n=args.n,
        origin="minted",
        level=args.level,
        suite=args.suite,
        ladder=args.ladder,
    )
    return [
        FrozenItem(
            unit_key=instance_key(instance),
            label=label,
            lang=args.lang,
            seed=seed,
            index=index,
            instance=instance,
            prompt=render_prompt(instance),
        )
        for index, instance in enumerate(plan)
    ]


def build_all(label: str) -> list[FrozenItem]:
    """`label`'s frozen items of every seed in `FROZEN_SEEDS`, in seed and then plan order."""
    return [item for seed in FROZEN_SEEDS for item in build(label, seed)]


def dump_line(item: FrozenItem) -> str:
    """`item` as one line of a frozen file, its newline included."""
    data = item.model_dump(mode="json")
    return json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n"


def load(path: Path) -> list[FrozenItem]:
    """The items of a frozen JSONL file, in file order."""
    with path.open(encoding="utf-8") as lines:
        return [FrozenItem.model_validate_json(line) for line in lines if line.strip()]


def template_versions(label: str) -> dict[str, str]:
    """The template versions a minted single-sample run of `label` without repair rounds
    records in its manifest (`run.suite_fields`): every `*_template_version` field it sets."""
    args = FROZEN_SUITES[label]
    fields = suite_fields(
        suite=args.suite,
        lang=args.lang,
        level=args.level,
        ladder=args.ladder,
        compose=1,
        repair_rounds=0,
        feedback="located",
        origin="minted",
    )
    return {
        name: value
        for name, value in fields.items()
        if name.endswith("_template_version") and value is not None
    }


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest(files: dict[str, bytes]) -> dict[str, Any]:
    """The set's `manifest.json` content for `files` (file name to its bytes): the frozen
    version, the installed denckring version, each label's template versions and each file's
    line count and SHA-256."""
    return {
        "frozen_version": FROZEN_VERSION,
        "denckring_version": package_version("denckring"),
        "template_versions": {label: template_versions(label) for label in FROZEN_SUITES},
        "files": {
            name: {"lines": data.count(b"\n"), "sha256": _digest(data)}
            for name, data in files.items()
        },
    }


def dump_manifest(content: dict[str, Any]) -> str:
    """The manifest as written: indented by 2, keys sorted, a trailing newline."""
    return json.dumps(content, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def write_set(out: Path) -> dict[str, Any]:
    """Write the frozen set into the new directory `out` (refused if it exists): one
    `<label>.jsonl` per frozen label and `manifest.json`. Returns the manifest."""
    out.mkdir(parents=True, exist_ok=False)
    files: dict[str, bytes] = {}
    for label in FROZEN_SUITES:
        data = "".join(dump_line(item) for item in build_all(label)).encode("utf-8")
        name = f"{label}.jsonl"
        (out / name).write_bytes(data)
        files[name] = data
    content = manifest(files)
    (out / "manifest.json").write_bytes(dump_manifest(content).encode("utf-8"))
    return content
