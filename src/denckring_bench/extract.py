"""Extract constrained text from model responses.

Extraction never alters text inside the fence. Line structure is preserved exactly as the model
generated it, including blank lines and indentation — this matters for checkers that validate
acrostics, stanzas, and other format rules.

CRLF line endings (`\\r\\n`) are normalized to LF (`\\n`) to ensure consistent line handling
across platforms.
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
        2. If exactly one fenced block exists, extract its content (fenced status).
        3. If more than one fenced block or unclosed fence, return ambiguous.
        4. If no fence: stripped response (bare) or empty if only whitespace.
    """
    # Normalize CRLF to LF
    response = response.replace("\r\n", "\n")

    # Check refusal first
    if stop_reason == "refusal":
        return Extraction(status="refused", text=None)

    # Look for fenced blocks: ``` with optional info string on its own line
    # Match fence markers: ``` at start of line, optional non-newline non-backtick info
    fence_matches = list(re.finditer(r"^```[^\n`]*$", response, re.MULTILINE))

    if len(fence_matches) == 2:
        # Exactly one fence pair
        start_match = fence_matches[0]
        end_match = fence_matches[1]

        # Content starts after the opening fence line
        start_pos = start_match.end()
        # Skip the newline after the opening fence if it exists
        if start_pos < len(response) and response[start_pos] == "\n":
            start_pos += 1

        # Content ends at the start of the closing fence line
        end_pos = end_match.start()
        # Strip exactly one trailing newline before the closing fence
        if end_pos > 0 and response[end_pos - 1] == "\n":
            end_pos -= 1

        content = response[start_pos:end_pos]
        return Extraction(status="fenced", text=content)

    elif len(fence_matches) > 2:
        # Multiple fenced blocks
        return Extraction(status="ambiguous", text=None)

    elif len(fence_matches) == 1:
        # Unclosed fence (only one fence marker found)
        return Extraction(status="ambiguous", text=None)

    # No fenced blocks
    # Strip leading and trailing blank lines
    stripped = response.strip()

    if not stripped:
        return Extraction(status="empty", text=None)

    return Extraction(status="bare", text=stripped)
