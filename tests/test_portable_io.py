"""Text I/O behaves the same on every platform (CI runs Windows and macOS too).

Every text read or write names its encoding (Windows defaults to cp1252), and every text the bench
writes pins `newline="\\n"` (Windows would otherwise write CRLF, so a result file would not be
byte for byte the same).
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_IO = {"open", "read_text", "write_text"}


def _mode(call: ast.Call) -> str:
    """The mode an `open` call states, or "r"."""
    for keyword in call.keywords:
        if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
            return str(keyword.value.value)
    if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
        return call.args[0].value
    if len(call.args) > 1 and isinstance(call.args[1], ast.Constant):
        return str(call.args[1].value)
    return "r"


def offenders(source: str, *, writes_need_newline: bool) -> list[str]:
    """The text I/O calls in `source` that leave encoding or newline to the platform."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name not in TEXT_IO:
            continue
        keywords = {k.arg for k in node.keywords}
        if name == "open":
            mode = _mode(node)
            if "b" in mode:
                continue
            writes = any(c in mode for c in "wax")
        else:
            writes = name == "write_text"
        # `read_text("utf-8")` and importlib's `read_text("direct_url.json")` name it positionally.
        positional = name == "read_text" and bool(node.args)
        if "encoding" not in keywords and not positional:
            found.append(f"{node.lineno}: {name} without encoding")
        if writes_need_newline and writes and "newline" not in keywords:
            found.append(f"{node.lineno}: {name} without newline")
    return found


def test_the_guard_catches_what_it_forbids() -> None:
    bad = 'p.write_text("x")\nopen(p, "w", encoding="utf-8")\np.read_text()\n'
    assert offenders(bad, writes_need_newline=True) == [
        "1: write_text without encoding",
        "1: write_text without newline",
        "2: open without newline",
        "3: read_text without encoding",
    ]
    good = (
        'p.write_text("x", encoding="utf-8", newline="\\n")\nopen(p, "rb")\np.read_text("utf-8")\n'
    )
    assert offenders(good, writes_need_newline=True) == []


def test_src_pins_encoding_and_newline() -> None:
    bad = {
        str(path.relative_to(ROOT)): found
        for path in sorted(ROOT.joinpath("src").rglob("*.py"))
        if (found := offenders(path.read_text(encoding="utf-8"), writes_need_newline=True))
    }
    assert not bad, bad


def test_tests_pin_encoding() -> None:
    bad = {
        str(path.relative_to(ROOT)): found
        for path in sorted(ROOT.joinpath("tests").rglob("*.py"))
        if (found := offenders(path.read_text(encoding="utf-8"), writes_need_newline=False))
    }
    assert not bad, bad
