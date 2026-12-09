"""`CITATION.cff` names the author by handle only and tracks the package version."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFF = (ROOT / "CITATION.cff").read_text(encoding="utf-8")


def _top_level(key: str) -> str:
    match = re.search(rf"^{key}:\s*(.+)$", CFF, flags=re.MULTILINE)
    assert match, f"CITATION.cff has no top-level {key}"
    return match.group(1).strip().strip("\"'")


def test_the_citation_version_is_the_package_version() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert _top_level("version") == pyproject["project"]["version"]


def test_the_citation_names_the_author_by_handle_only() -> None:
    assert re.search(r"^\s*-\s*alias:\s*senzelden\s*$", CFF, flags=re.MULTILINE)
    keys = set(re.findall(r"^\s*(?:-\s*)?([A-Za-z-]+):", CFF, flags=re.MULTILINE))
    assert not keys & {"email", "given-names", "family-names"}


def test_the_citation_is_cff_1_2_0_software() -> None:
    assert _top_level("cff-version") == "1.2.0"
    assert _top_level("type") == "software"
