"""Where the installed `denckring` came from, when it is not a release (ruling R26).

A released install from an index leaves no `direct_url.json` (PEP 610); a path, editable, VCS
or archive install does. The bench depends on the released `denckring` from PyPI (spec D1), so
this is `None` in a normal install. Anyone who points `denckring` at a checkout (as the first
live runs did) gets a `denckring.__version__` naming a release the code is not. So the manifest
records the direct URL, and for a local directory the checkout's `HEAD` and whether it had
uncommitted changes: a number from unreleased code must say which code. A live run refuses such
an install unless explicitly allowed.
"""

import json
import subprocess
from importlib.metadata import distribution
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

from pydantic import BaseModel, ConfigDict

DISTRIBUTION = "denckring"


class UpstreamSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    #: The installed distribution's `direct_url.json`, as recorded by the installer.
    direct_url: dict[str, Any]
    #: `git rev-parse HEAD` in the local directory; `None` if not a local git checkout.
    git_head: str | None
    #: Whether `git status --porcelain` listed anything; `None` if not a local git checkout.
    dirty: bool | None


def _git(path: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=False
        )
    except OSError:  # no git on PATH
        return None
    return done.stdout if done.returncode == 0 else None


def upstream_source(dist: str = DISTRIBUTION) -> UpstreamSource | None:
    """`None` for an index install; otherwise the direct URL and, for a directory, its git state."""
    raw = distribution(dist).read_text("direct_url.json")
    if raw is None:
        return None
    direct_url: dict[str, Any] = json.loads(raw)
    head: str | None = None
    dirty: bool | None = None
    parsed = urlparse(direct_url.get("url", ""))
    if parsed.scheme == "file" and "dir_info" in direct_url:
        path = Path(url2pathname(parsed.path))
        rev = _git(path, "rev-parse", "HEAD")
        status = _git(path, "status", "--porcelain")
        if rev is not None and status is not None:
            head, dirty = rev.strip(), bool(status.strip())
    return UpstreamSource(direct_url=direct_url, git_head=head, dirty=dirty)


class BenchSource(BaseModel):
    """The bench's own checkout, so a number says which bench code measured it (ruling R41)."""

    model_config = ConfigDict(frozen=True)

    #: `git rev-parse HEAD` of this repository.
    git_head: str
    #: Whether `git status --porcelain` listed anything (untracked files included).
    dirty: bool


#: The checkout this file is in: `src/denckring_bench/upstream.py` -> the repository root.
_CHECKOUT_ROOT = Path(__file__).resolve().parents[2]


def bench_source(root: Path = _CHECKOUT_ROOT) -> BenchSource | None:
    """`root`'s git `HEAD` and dirty flag; `None` unless `root` is itself a git checkout's top
    level. An installed copy (in `site-packages`, even one inside some other repository's
    virtualenv) is not, so it records nothing rather than another repository's commit."""
    top = _git(root, "rev-parse", "--show-toplevel")
    if top is None or Path(top.strip()).resolve() != root.resolve():
        return None
    rev = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain")
    if rev is None or status is None:
        return None
    return BenchSource(git_head=rev.strip(), dirty=bool(status.strip()))
