"""Extract constrained text from model responses.

Extraction never alters text inside the fence. Line structure is preserved exactly as the model
generated it, including blank lines and indentation — this matters for checkers that validate
acrostics, stanzas, and other format rules.

CRLF line endings (`\\r\\n`) are normalized to LF (`\\n`) — the only sanctioned change to
response text. This ensures consistent line handling across platforms.

A well-formed fence is 3+ backticks at column 0, optionally followed by an info string and
trailing spaces on the opening line. The closing fence must have the same number of backticks
and only spaces/tabs after (no content). Indented backticks are not fences. When no well-formed
fence exists, the response is bare (not fenced) — it may contain commentary around content.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

ExtractionStatus = Literal["fenced", "bare", "empty", "ambiguous", "refused"]


class Extraction(BaseModel):
    """Result of extracting text from a model response."""

    model_config = ConfigDict(frozen=True)

    status: ExtractionStatus
    text: str | None


def extract(response: str, *, stop_reason: str | None = None) -> Extraction:
    """Extract text from a model response.

    Args:
        response: The model's response text.
        stop_reason: The model's stop reason (e.g., "refusal", "end_turn").

    Returns:
        An Extraction with status and text (or None if status is not fenced/bare).

    Logic:
        1. If stop_reason is "refusal", return refused status.
        2. If exactly one well-formed fenced block exists, extract its content (fenced).
        3. Multiple, unclosed, or mismatched fences → ambiguous.
        4. No well-formed fence: bare text (leading/trailing blank lines stripped) or empty.
    """
    # Normalize CRLF to LF — the only permitted alteration
    response = response.replace("\r\n", "\n")

    # Check refusal first
    if stop_reason == "refusal":
        return Extraction(status="refused", text=None)

    # Find all fence-like lines: 3+ backticks at column 0
    # Pattern matches: backticks, optional info (non-backtick), optional trailing spaces
    fence_pattern = r"^(`{3,})[^\n`]*[ \t]*$"
    fences = []  # List of (backtick_count, start_pos, end_pos)

    for match in re.finditer(fence_pattern, response, re.MULTILINE):
        backtick_count = len(match.group(1))
        fences.append((backtick_count, match.start(), match.end()))

    # Find all non-overlapping fence pairs
    pairs = []  # List of (opening_idx, closing_idx) pairs
    used = set()  # Track which fences are part of a pair

    for i in range(len(fences)):
        if i in used:
            continue
        opening_ticks, open_start, open_end = fences[i]

        # Find the first closing fence after this opening with matching backtick count
        for j in range(i + 1, len(fences)):
            if j in used:
                continue
            closing_ticks, close_start, close_end = fences[j]
            if closing_ticks == opening_ticks:
                # Found a matching pair
                pairs.append((i, j))
                used.add(i)
                used.add(j)
                break

    # Return based on number of pairs found
    if len(pairs) == 1:
        # Exactly one fence pair
        i, j = pairs[0]
        open_end = fences[i][2]
        close_start = fences[j][1]

        # Content starts after opening fence line (skip newline if present)
        start_pos = open_end
        if start_pos < len(response) and response[start_pos] == "\n":
            start_pos += 1

        # Content ends before closing fence line (strip trailing newline)
        end_pos = close_start
        if end_pos > 0 and response[end_pos - 1] == "\n":
            end_pos -= 1

        content = response[start_pos:end_pos]
        return Extraction(status="fenced", text=content)

    elif len(pairs) > 1:
        # Multiple fence pairs found → ambiguous
        return Extraction(status="ambiguous", text=None)

    elif len(fences) >= 1:
        # One or more fences but no complete pairs → ambiguous
        return Extraction(status="ambiguous", text=None)

    # No well-formed fences found
    # Strip only leading and trailing blank lines (whitespace-only lines)
    stripped = _strip_blank_lines(response)

    if not stripped:
        return Extraction(status="empty", text=None)

    return Extraction(status="bare", text=stripped)


def _strip_blank_lines(text: str) -> str:
    """Strip leading and trailing blank lines (whitespace-only lines).

    Interior blank lines and line-internal spacing preserved exactly.
    Empty text returns empty string.
    """
    lines = text.split("\n")

    # Find first non-blank line
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1

    # Find last non-blank line
    end = len(lines)
    while end > start and not lines[end - 1].strip():
        end -= 1

    if start >= end:
        # All blank lines or empty
        return ""

    return "\n".join(lines[start:end])
