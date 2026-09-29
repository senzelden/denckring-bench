"""Tests for extraction of constrained text from model responses."""

import pytest
from pydantic import ValidationError

from denckring_bench.extract import extract

# Test cases: (response, stop_reason, expected_status, expected_text, test_id)
EXTRACT_TEST_CASES = [
    # Fenced blocks: basic variants
    ("```\nHello, world\n```", None, "fenced", "Hello, world", "fenced_simple"),
    (
        "```python\nprint('hello')\n```",
        None,
        "fenced",
        "print('hello')",
        "fenced_with_info_string",
    ),
    (
        "Here is my poem:\n```\nRoses are red\n```",
        None,
        "fenced",
        "Roses are red",
        "fenced_with_commentary_before",
    ),
    (
        "```\nHello\n```\nThat's all!",
        None,
        "fenced",
        "Hello",
        "fenced_with_commentary_after",
    ),
    (
        "Here:\n```\nContent\n```\nDone!",
        None,
        "fenced",
        "Content",
        "fenced_with_commentary_before_and_after",
    ),
    # Fenced: whitespace preservation
    (
        "```\n  Line 1\n\n  Line 3\n```",
        None,
        "fenced",
        "  Line 1\n\n  Line 3",
        "fenced_preserves_interior_whitespace",
    ),
    (
        "```\nContent\n```",
        None,
        "fenced",
        "Content",
        "fenced_strips_single_trailing_newline",
    ),
    (
        "```\nContent\n\n\n```",
        None,
        "fenced",
        "Content\n\n",
        "fenced_preserves_multiple_trailing_newlines",
    ),
    ("```\n```", None, "empty", None, "fenced_empty_content"),
    ("```\n  \n\t\n```", None, "empty", None, "fenced_whitespace_only_content"),
    ("Here:\n```\n \n```\nDone", None, "empty", None, "fenced_whitespace_with_commentary"),
    # Fenced: info string variants
    ("```python\nContent\n```", None, "fenced", "Content", "fence_info_python"),
    ("```javascript\nContent\n```", None, "fenced", "Content", "fence_info_javascript"),
    ("``` python\nContent\n```", None, "fenced", "Content", "fence_info_with_space"),
    # Fenced: interior structure
    (
        "```\n  Indented\n```",
        None,
        "fenced",
        "  Indented",
        "fenced_preserves_leading_interior_spaces",
    ),
    # Controller ruling R14: 4+ backticks
    (
        "````\nContent in 4-backtick\n````",
        None,
        "fenced",
        "Content in 4-backtick",
        "fence_4_backticks",
    ),
    (
        "````\nLine 1\n```\nLine 3\n````",
        None,
        "fenced",
        "Line 1\n```\nLine 3",
        "fence_4_backticks_content_has_3backticks",
    ),
    # Controller ruling R14: indented fence is not a fence
    (
        "  ```\nContent\n  ```",
        None,
        "bare",
        "  ```\nContent\n  ```",
        "indented_fence_is_bare",
    ),
    # Controller ruling R14: mismatched backticks same line
    ("```\nabc```", None, "ambiguous", None, "mismatched_backticks_same_line"),
    # Controller ruling R14: trailing spaces on closing fence
    (
        "```   \nContent\n```   ",
        None,
        "fenced",
        "Content",
        "fence_trailing_spaces",
    ),
    # Bare text variants
    ("Just some text", None, "bare", "Just some text", "bare_simple"),
    ("\n\n  \nHello", None, "bare", "Hello", "bare_with_leading_blank_lines"),
    ("Hello\n\n  \n", None, "bare", "Hello", "bare_with_trailing_blank_lines"),
    (
        "  Line 1\n\n  Line 3  ",
        None,
        "bare",
        "  Line 1\n\n  Line 3  ",
        "bare_preserves_interior_whitespace_and_trailing_spaces",
    ),
    # Empty/whitespace
    ("", None, "empty", None, "empty_response"),
    ("   \n\n  \t  \n", None, "empty", None, "whitespace_only_response"),
    # Multiple/unclosed fences
    (
        "```\nFirst\n```\n\n```\nSecond\n```",
        None,
        "ambiguous",
        None,
        "two_fenced_blocks",
    ),
    ("```\nNot closed", None, "ambiguous", None, "unclosed_fence"),
    # Regression tests: unpaired extra fence and closing fence with info
    (
        "```\nA\n```\nB\n```",
        None,
        "ambiguous",
        None,
        "regression_unpaired_extra_fence",
    ),
    (
        "```\nA\n```\nB",
        None,
        "fenced",
        "A",
        "commentary_after_closed_block",
    ),
    (
        "```\nA\n```python\n```",
        None,
        "fenced",
        "A\n```python",
        "closing_fence_cannot_have_info_string",
    ),
    # Refusal override
    (
        "```\nI can't do that\n```",
        "refusal",
        "refused",
        None,
        "refusal_overrides_fenced",
    ),
    ("I can't help", "refusal", "refused", None, "refusal_overrides_bare"),
    ("", "refusal", "refused", None, "refusal_overrides_empty"),
    # Other stop reasons ignored
    (
        "```\nContent\n```",
        "end_turn",
        "fenced",
        "Content",
        "other_stop_reason_ignored",
    ),
    ("```\nContent\n```", None, "fenced", "Content", "none_stop_reason"),
    # CRLF normalization
    (
        "```\r\nLine 1\r\nLine 2\r\n```",
        None,
        "fenced",
        "Line 1\nLine 2",
        "crlf_in_fenced",
    ),
    ("Line 1\r\nLine 2\r\n", None, "bare", "Line 1\nLine 2", "crlf_in_bare"),
    # Controller ruling R15: single-line "```text```" is bare (not well-formed fence)
    (
        "```single line```",
        None,
        "bare",
        "```single line```",
        "single_line_text_is_bare",
    ),
]


@pytest.mark.parametrize(
    "response,stop_reason,expected_status,expected_text,test_id",
    EXTRACT_TEST_CASES,
    ids=[case[4] for case in EXTRACT_TEST_CASES],
)
def test_extract(
    response: str,
    stop_reason: str | None,
    expected_status: str,
    expected_text: str | None,
    test_id: str,
) -> None:
    """Parametrized extraction tests covering all status paths and edge cases."""
    result = extract(response, stop_reason=stop_reason)
    assert result.status == expected_status, f"[{test_id}] Wrong status"
    assert result.text == expected_text, f"[{test_id}] Wrong text"


def test_extraction_is_frozen() -> None:
    """Extraction objects are frozen (immutable)."""
    result = extract("test")
    with pytest.raises(ValidationError):
        result.text = "modified"
