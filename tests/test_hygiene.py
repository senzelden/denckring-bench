"""Tracked files carry no local path and no personal e-mail address (spec D21, R213)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# Written so that this file does not itself match what it forbids.
LOCAL_PATH = re.compile(r"/(?:home|Users)/")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
#: Generated, and its text is the registry's, not ours.
EXCLUDED = {"uv.lock"}


def tracked_text_files() -> list[Path]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    ).stdout.decode()
    paths = [ROOT / name for name in out.split("\0") if name and name not in EXCLUDED]
    return [p for p in paths if p.is_file() and b"\0" not in p.read_bytes()]


def offenders_in(text: str, *, allow_noreply: bool = False) -> list[str]:
    """E-mail addresses in `text`, the `noreply` ones excepted when allowed."""
    return [
        m.group(0)
        for m in EMAIL.finditer(text)
        if not (allow_noreply and m.group(0).split("@")[0].lower().endswith("noreply"))
    ]


def offenders(pattern: re.Pattern[str], *, allow_noreply: bool = False) -> list[str]:
    found = []
    for path in tracked_text_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        if pattern is EMAIL:
            hits = offenders_in(text, allow_noreply=allow_noreply)
        else:
            hits = [m.group(0) for m in pattern.finditer(text)]
        found += [f"{path.relative_to(ROOT)}: {hit}" for hit in hits]
    return found


def test_no_tracked_file_names_a_local_path() -> None:
    assert offenders(LOCAL_PATH) == []


def test_no_tracked_file_names_an_email_address() -> None:
    assert offenders(EMAIL, allow_noreply=True) == []


def test_the_patterns_catch_what_they_exist_for() -> None:
    assert LOCAL_PATH.search("file:///" + "home/someone/code")
    assert LOCAL_PATH.search("/" + "Users/someone/code")
    assert EMAIL.search("a person <first.last" + "@example.org>")
    assert not offenders_in("mail noreply" + "@anthropic.com", allow_noreply=True)
    assert not LOCAL_PATH.search("file:///path/to/denckring")
