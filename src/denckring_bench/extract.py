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
        2. Parse fences using a line-based state machine (outside/inside block).
        3. Return status based on number of completed fence blocks: 0→bare, 1→fenced (empty
           if its content is whitespace-only), ≥2→ambiguous.
        4. Unclosed block at end of input → ambiguous.
    """
    # Normalize CRLF to LF — the only permitted alteration
    response = response.replace("\r\n", "\n")

    # Check refusal first
    if stop_reason == "refusal":
        return Extraction(status="refused", text=None)

    # Line-based state machine for fence parsing
    lines = response.split("\n")
    blocks: list[tuple[list[str], int]] = []  # (content_lines, block_length)
    current_content: list[str] = []  # Lines inside current block
    block_length = 0  # Expected closing fence length
    in_block = False  # Are we currently inside a block?

    # Pattern for opening fence: 3+ backticks, optional non-backtick info, optional spaces
    open_pattern = re.compile(r"^(`{3,})[^`]*[ \t]*$")
    # Pattern for closing fence: exactly n backticks followed only by optional spaces/tabs
    # (will be checked dynamically based on block_length)

    for line in lines:
        if not in_block:
            # Outside a block: check for opening fence
            match = open_pattern.match(line)
            if match:
                # Found opening fence
                block_length = len(match.group(1))
                in_block = True
                current_content = []
            # Else: ignore (commentary)
        else:
            # Inside a block: check for closing fence
            # Closing fence must be exactly block_length backticks + only spaces/tabs
            close_match = re.match(r"^(`{" + str(block_length) + r"})[ \t]*$", line)
            if close_match:
                # Found matching closing fence
                blocks.append((current_content, block_length))
                in_block = False
                current_content = []
                block_length = 0
            else:
                # Regular content line
                current_content.append(line)

    # Check final state
    if in_block:
        # Ended while inside a block → ambiguous
        return Extraction(status="ambiguous", text=None)

    # Determine return status based on number of completed blocks
    if len(blocks) == 0:
        # No completed blocks: bare path
        stripped = _strip_blank_lines(response)
        if not stripped:
            return Extraction(status="empty", text=None)
        return Extraction(status="bare", text=stripped)

    elif len(blocks) == 1:
        # Exactly one completed block: fenced
        content_lines, _ = blocks[0]
        text = "\n".join(content_lines)
        if not text.strip():
            return Extraction(status="empty", text=None)
        return Extraction(status="fenced", text=text)

    else:
        # Multiple completed blocks: ambiguous
        return Extraction(status="ambiguous", text=None)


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
