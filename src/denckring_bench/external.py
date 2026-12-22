"""Published scores of other benchmarks beside the bench's headlines (R216): read from a TOML file
that names its source, version and access date, and printed side by side, never combined with the
bench's own numbers. A score is listed with the variant (reasoning level) its source measured, and
`index_same_level` and `ifbench_same_level` say whether that is the level the bench ran."""

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    version: str
    accessed: str
    note: str = ""


class Score(BaseModel):
    """One model's published scores; a missing score is left out, never zero."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model_id: str
    url: str
    index: float | None = None
    index_variant: str = ""
    ifbench: float | None = None
    ifbench_variant: str = ""
    #: Whether each score's variant is the reasoning level the bench ran (False when the source
    #: names no level).
    index_same_level: bool = False
    ifbench_same_level: bool = False

    @model_validator(mode="after")
    def _a_level_match_names_its_level(self) -> "Score":
        for what, value, variant, same in (
            ("index", self.index, self.index_variant, self.index_same_level),
            ("ifbench", self.ifbench, self.ifbench_variant, self.ifbench_same_level),
        ):
            if same and (value is None or not variant):
                raise ValueError(
                    f"{self.model_id}: {what}_same_level needs a {what} and its variant"
                )
        return self


class External(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source: Source
    model: list[Score] = Field(default_factory=list)


def load(path: Path) -> External:
    """The file at `path`; `ValueError` (pydantic's `ValidationError` is one) if it is malformed
    or names a model twice."""
    data = External.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    ids = [s.model_id for s in data.model]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: a model is listed twice")
    return data


def _cell(value: float | None, variant: str, same_level: bool) -> str:
    if value is None:
        return "-"
    shown = f"{value:g}"
    shown = f"{shown} ({variant})" if variant else shown
    return shown if same_level else shown + "*"


def table(external: External, headlines: list[dict[str, Any]], order: list[str]) -> str:
    """Our headline per language beside the source's index and IFBench, models in `order`; a
    model the file does not list gets dashes. `*` marks a score not at the bench's reasoning
    level, or one whose source names no level."""
    ours = {(h["model_id"], h["lang"]): h["mean"] for h in headlines}
    scores = {s.model_id: s for s in external.model}
    src = external.source
    head = [
        "Model",
        "English",
        "German",
        f"{src.name} {src.version}",
        "IFBench",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for model in order:
        s = scores.get(model)
        en, de = ours.get((model, "en")), ours.get((model, "de"))
        cells = [
            model,
            "-" if en is None else f"{en:.3f}",
            "-" if de is None else f"{de:.3f}",
            "-" if s is None else _cell(s.index, s.index_variant, s.index_same_level),
            "-" if s is None else _cell(s.ifbench, s.ifbench_variant, s.ifbench_same_level),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        f"{src.name} {src.version}, read {src.accessed}. `*`: not at the reasoning level the "
        f"bench ran, or the source names no level. {src.note}".rstrip()
    )
    return "\n".join(lines) + "\n"
