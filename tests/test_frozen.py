"""The frozen set (spec D19, R197, R203): the committed `frozen/v1/` is what `freeze` writes, its
prompts are the ones a run sends, its keys are the units', and its manifest describes it."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from denckring_bench import frozen
from denckring_bench.cli import app
from denckring_bench.fakes import witness_fake
from denckring_bench.mint import Instance
from denckring_bench.models import SamplingParams
from denckring_bench.pooling import instance_key, label_of
from denckring_bench.run import plan_instances, run, select_rows

#: The committed set, found from this file so a fresh checkout and CI find it too.
COMMITTED = Path(__file__).resolve().parent.parent / "frozen" / f"v{frozen.FROZEN_VERSION}"

CLOCK = datetime(2026, 11, 1, tzinfo=UTC)


def _files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def test_the_labels_are_the_headline_labels_in_both_languages() -> None:
    for label, args in frozen.FROZEN_SUITES.items():
        assert label == label_of(args.suite, args.level, None, args.ladder, args.lang)
    english = {label for label, args in frozen.FROZEN_SUITES.items() if args.lang == "en"}
    assert english == {
        "constraints-hard", "lipograms", "lipograms-length", "chronogram", "vigilance"
    }  # fmt: skip
    assert set(frozen.FROZEN_SUITES) == english | {f"{label}-de" for label in english}
    assert frozen.FROZEN_SEEDS == (1, 2, 3)


def test_rebuilding_the_set_gives_the_committed_bytes(tmp_path: Path) -> None:
    out = tmp_path / "v1"
    frozen.write_set(out)
    built, committed = _files(out), _files(COMMITTED)
    assert sorted(built) == sorted(committed)
    for name, data in built.items():
        assert data == committed[name], f"{name} moved: write a new frozen version"


@pytest.mark.parametrize("label", list(frozen.FROZEN_SUITES))
def test_the_frozen_prompts_are_the_first_prompts_a_run_sends(label: str) -> None:
    args = frozen.FROZEN_SUITES[label]
    rows, excluded = select_rows(args.suite, args.lang, args.ladder, args.level)
    plan = plan_instances(
        rows, lang=args.lang, seed=1, n=args.n, origin="minted", level=args.level,
        suite=args.suite, ladder=args.ladder,
    )  # fmt: skip
    result = run(
        rows, witness_fake(plan), SamplingParams(max_tokens=64), lang=args.lang, seed=1,
        n=args.n, origin="minted", limit=None, excluded=excluded, clock=lambda: CLOCK,
        level=args.level, suite=args.suite, ladder=args.ladder,
    )  # fmt: skip
    items = [item for item in frozen.load(COMMITTED / f"{label}.jsonl") if item.seed == 1]
    assert [item.prompt for item in items] == [record.prompt for record in result.records]
    assert [item.instance for item in items] == [record.instance for record in result.records]
    assert [item.index for item in items] == list(range(len(items)))


@pytest.mark.parametrize("label", list(frozen.FROZEN_SUITES))
def test_every_line_is_keyed_by_its_instance_in_seed_then_plan_order(label: str) -> None:
    lines = (COMMITTED / f"{label}.jsonl").read_text(encoding="utf-8").splitlines()
    seeds = []
    for line in lines:
        data = json.loads(line)
        assert data["unit_key"] == instance_key(Instance.model_validate(data["instance"]))
        assert data["label"] == label and data["lang"] == frozen.FROZEN_SUITES[label].lang
        seeds.append(data["seed"])
    assert seeds == sorted(seeds) and set(seeds) == set(frozen.FROZEN_SEEDS)


def test_the_manifest_describes_the_files() -> None:
    manifest = json.loads((COMMITTED / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["frozen_version"] == frozen.FROZEN_VERSION
    files = {name: data for name, data in _files(COMMITTED).items() if name != "manifest.json"}
    assert sorted(manifest["files"]) == sorted(f"{label}.jsonl" for label in frozen.FROZEN_SUITES)
    for name, data in files.items():
        entry = manifest["files"][name]
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["lines"] == len(data.decode("utf-8").splitlines())
        assert data.endswith(b"\n")


def test_a_frozen_item_refuses_a_key_that_is_not_its_instances() -> None:
    item = frozen.build("vigilance", 1)[0]
    data = item.model_dump(mode="json")
    data["unit_key"] = "0" * 16
    with pytest.raises(ValueError, match="unit_key"):
        frozen.FrozenItem.model_validate(data)


def test_freeze_refuses_an_existing_directory(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["freeze", "--out", str(tmp_path)])
    assert result.exit_code == 2
    assert "exists" in result.output
    assert list(tmp_path.iterdir()) == []
