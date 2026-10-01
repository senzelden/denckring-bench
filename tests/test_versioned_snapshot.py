"""The versioned snapshot helper (final review M2): content cannot change under a version."""

from pathlib import Path

import pytest
import versioned_snapshot
from versioned_snapshot import UnbumpedSnapshot, check, write


def test_new_content_needs_a_new_version_and_the_history_keeps_every_version(
    tmp_path: Path,
) -> None:
    path = tmp_path / "snapshot.json"
    write(path, {"v": "1"}, ["a"])
    write(path, {"v": "1"}, ["a"])
    with pytest.raises(UnbumpedSnapshot, match="v=1"):
        write(path, {"v": "1"}, ["b"])
    check(path, {"v": "1"}, ["a"])
    write(path, {"v": "2"}, ["b"])
    check(path, {"v": "2"}, ["b"])
    history = versioned_snapshot._load(path)["history"]
    assert set(history) == {"v=1", "v=2"}


def test_check_fails_on_changed_content_or_a_bump_alone(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.json"
    write(path, {"v": "1"}, ["a"])
    with pytest.raises(AssertionError, match="changed under v=1"):
        check(path, {"v": "1"}, ["b"])
    with pytest.raises(AssertionError, match="written at"):
        check(path, {"v": "2"}, ["a"])


def test_check_fails_on_content_edited_by_hand(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.json"
    write(path, {"v": "1"}, ["a"])
    path.write_text(path.read_text(encoding="utf-8").replace('"a"', '"b"'), encoding="utf-8")
    with pytest.raises(AssertionError, match="not the one its history records"):
        check(path, {"v": "1"}, ["b"])
