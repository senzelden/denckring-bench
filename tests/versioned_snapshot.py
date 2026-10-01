"""Committed snapshots tied to a version (final review I1, M2).

A snapshot file records the versions it was written at, the content, and an append-only
`history` of the content's digest under each version it has been written at. `write` refuses to
record new content under a version already in the history, so the content cannot change without
a bump; `check` fails when the content or the versions alone change.
"""

import hashlib
import json
from pathlib import Path
from typing import Any


def digest(content: object) -> str:
    """The SHA-256 of the content's canonical JSON."""
    canonical = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def history_key(versions: dict[str, str]) -> str:
    """The history's key for these versions, such as `composite_draw_version=1`."""
    return ",".join(f"{name}={value}" for name, value in sorted(versions.items()))


def _load(path: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


class UnbumpedSnapshot(ValueError):
    """New content under versions whose content the history already records."""


def write(path: Path, versions: dict[str, str], content: object) -> None:
    """Rewrite the snapshot with this content at these versions, keeping the history."""
    history: dict[str, str] = _load(path)["history"] if path.exists() else {}
    key, new = history_key(versions), digest(content)
    if history.get(key, new) != new:
        raise UnbumpedSnapshot(
            f"{path.name}: the content changed under {key}, which the history records: bump the "
            "version first"
        )
    history[key] = new
    snapshot = {**versions, "history": history, "content": content}
    path.write_text(json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def check(path: Path, versions: dict[str, str], content: object) -> None:
    """Assert the snapshot was written at these versions, its content is what the history
    records under them, and the content now is the same."""
    recorded = _load(path)
    key = history_key(versions)
    written_at = {name: recorded.get(name) for name in versions}
    assert written_at == versions, (
        f"{path.name} was written at {written_at}, not {versions}: rewrite it at the new version"
    )
    assert recorded["history"].get(key) == digest(recorded["content"]), (
        f"{path.name}: its content is not the one its history records under {key}"
    )
    assert digest(content) == recorded["history"][key], (
        f"the content of {path.name} changed under {key}: bump the version and rewrite the "
        "snapshot (its `write` refuses new content under a recorded version)"
    )
