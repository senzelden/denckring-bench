"""Recording an unreleased upstream install (ruling R26), offline: faked distribution metadata."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from denckring_bench import upstream as upstream_module
from denckring_bench.upstream import BenchSource, UpstreamSource, bench_source, upstream_source


class _Dist:
    def __init__(self, direct_url: dict[str, Any] | None) -> None:
        self.raw = None if direct_url is None else json.dumps(direct_url)

    def read_text(self, name: str) -> str | None:
        assert name == "direct_url.json"
        return self.raw


def _install(monkeypatch: pytest.MonkeyPatch, direct_url: dict[str, Any] | None) -> None:
    monkeypatch.setattr(upstream_module, "distribution", lambda name: _Dist(direct_url))


def _git(path: Path, *args: str) -> str:
    base = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t"]
    base += ["-c", "commit.gpgsign=false"]
    return subprocess.run([*base, *args], capture_output=True, text=True, check=True).stdout


def test_an_index_install_has_no_upstream_source(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, None)
    assert upstream_source() is None


def test_a_path_install_records_head_and_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    _git(tmp_path, "add", "f.txt")
    _git(tmp_path, "commit", "-q", "-m", "c")
    head = _git(tmp_path, "rev-parse", "HEAD").strip()
    direct_url: dict[str, Any] = {"url": tmp_path.as_uri(), "dir_info": {"editable": True}}
    _install(monkeypatch, direct_url)
    assert upstream_source() == UpstreamSource(direct_url=direct_url, git_head=head, dirty=False)
    (tmp_path / "g.txt").write_text("y", encoding="utf-8")
    assert upstream_source() == UpstreamSource(direct_url=direct_url, git_head=head, dirty=True)


def test_a_path_install_outside_git_records_the_url_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    direct_url: dict[str, Any] = {"url": tmp_path.as_uri(), "dir_info": {}}
    _install(monkeypatch, direct_url)
    assert upstream_source() == UpstreamSource(direct_url=direct_url, git_head=None, dirty=None)


def test_a_vcs_install_is_unreleased_too(monkeypatch: pytest.MonkeyPatch) -> None:
    direct_url: dict[str, Any] = {
        "url": "https://example.org/d.git",
        "vcs_info": {"vcs": "git", "commit_id": "a"},
    }
    _install(monkeypatch, direct_url)
    assert upstream_source() == UpstreamSource(direct_url=direct_url, git_head=None, dirty=None)


def test_bench_source_records_head_and_dirty(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    _git(tmp_path, "add", "f.txt")
    _git(tmp_path, "commit", "-q", "-m", "c")
    head = _git(tmp_path, "rev-parse", "HEAD").strip()
    assert bench_source(tmp_path) == BenchSource(git_head=head, dirty=False)
    (tmp_path / "g.txt").write_text("y", encoding="utf-8")
    assert bench_source(tmp_path) == BenchSource(git_head=head, dirty=True)


def test_bench_source_is_none_outside_a_git_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert bench_source(tmp_path) is None


def test_bench_source_is_none_for_a_directory_inside_another_checkout(tmp_path: Path) -> None:
    """An installed copy under some other repository's tree must not record that repository."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    _git(tmp_path, "add", "f.txt")
    _git(tmp_path, "commit", "-q", "-m", "c")
    inner = tmp_path / "lib" / "site-packages"
    inner.mkdir(parents=True)
    assert bench_source(tmp_path) is not None  # the outer repository does have a HEAD
    assert bench_source(inner) is None


def test_the_default_root_is_this_checkout() -> None:
    """A git checkout records its own HEAD; a copy that is not one (an sdist) records nothing."""
    root = upstream_module._CHECKOUT_ROOT
    top = upstream_module._git(root, "rev-parse", "--show-toplevel")
    if top is not None and Path(top.strip()).resolve() == root.resolve():
        head = upstream_module._git(root, "rev-parse", "HEAD")
        assert head is not None
        source = bench_source()
        assert source is not None and source.git_head == head.strip()
    else:
        assert bench_source() is None
