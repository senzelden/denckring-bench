"""Tests for extraction of constrained text from model responses."""

from denckring_bench.extract import extract


class TestExtractionStatus:
    """Test extraction status detection."""

    def test_fenced_simple(self) -> None:
        """Exactly one fenced block returns fenced status."""
        response = "```\nHello, world\n```"
        result = extract(response)
        assert result.status == "fenced"
        assert result.text == "Hello, world"

    def test_fenced_with_info_string(self) -> None:
        """Fenced block with language info string."""
        response = "```python\nprint('hello')\n```"
        result = extract(response)
        assert result.status == "fenced"
        assert result.text == "print('hello')"

    def test_fenced_with_commentary_before(self) -> None:
        """Fenced block with text before it."""
        response = "Here is my poem:\n```\nRoses are red\n```"
        result = extract(response)
        assert result.status == "fenced"
        assert result.text == "Roses are red"

    def test_fenced_with_commentary_after(self) -> None:
        """Fenced block with text after it."""
        response = "```\nHello\n```\nThat's all!"
        result = extract(response)
        assert result.status == "fenced"
        assert result.text == "Hello"

    def test_fenced_with_commentary_before_and_after(self) -> None:
        """Fenced block surrounded by text."""
        response = "Here:\n```\nContent\n```\nDone!"
        result = extract(response)
        assert result.status == "fenced"
        assert result.text == "Content"

    def test_fenced_preserves_interior_whitespace(self) -> None:
        """Interior blank lines and indentation preserved exactly."""
        response = "```\n  Line 1\n\n  Line 3\n```"
        result = extract(response)
        assert result.status == "fenced"
        assert result.text == "  Line 1\n\n  Line 3"

    def test_fenced_strips_single_trailing_newline(self) -> None:
        """Exactly one trailing newline before closing fence is stripped."""
        response = "```\nContent\n```"
        result = extract(response)
        assert result.text == "Content"

    def test_fenced_preserves_multiple_trailing_newlines(self) -> None:
        """Multiple trailing newlines (all but one) are preserved."""
        response = "```\nContent\n\n\n```"
        result = extract(response)
        # The fence lines are stripped, and one trailing newline before ``` is removed
        assert result.text == "Content\n\n"

    def test_fenced_empty_content(self) -> None:
        """Empty fenced block."""
        response = "```\n```"
        result = extract(response)
        assert result.status == "fenced"
        assert result.text == ""

    def test_bare_simple(self) -> None:
        """No fence returns bare status."""
        response = "Just some text"
        result = extract(response)
        assert result.status == "bare"
        assert result.text == "Just some text"

    def test_bare_with_leading_blank_lines(self) -> None:
        """Bare text stripped of leading blank lines."""
        response = "\n\n  \nHello"
        result = extract(response)
        assert result.status == "bare"
        assert result.text == "Hello"

    def test_bare_with_trailing_blank_lines(self) -> None:
        """Bare text stripped of trailing blank lines."""
        response = "Hello\n\n  \n"
        result = extract(response)
        assert result.status == "bare"
        assert result.text == "Hello"

    def test_bare_preserves_interior_whitespace(self) -> None:
        """Interior blank lines and indentation preserved in bare text."""
        response = "  Line 1\n\n  Line 3  "
        result = extract(response)
        assert result.status == "bare"
        assert result.text == "Line 1\n\n  Line 3"

    def test_empty_response(self) -> None:
        """Completely empty response."""
        response = ""
        result = extract(response)
        assert result.status == "empty"
        assert result.text is None

    def test_whitespace_only_response(self) -> None:
        """Response with only whitespace."""
        response = "   \n\n  \t  \n"
        result = extract(response)
        assert result.status == "empty"
        assert result.text is None

    def test_two_fenced_blocks(self) -> None:
        """Multiple fenced blocks returns ambiguous."""
        response = "```\nFirst\n```\n\n```\nSecond\n```"
        result = extract(response)
        assert result.status == "ambiguous"
        assert result.text is None

    def test_unclosed_fence(self) -> None:
        """Unclosed fenced block returns ambiguous."""
        response = "```\nNot closed"
        result = extract(response)
        assert result.status == "ambiguous"
        assert result.text is None

    def test_refusal_stop_reason(self) -> None:
        """Refusal stop reason overrides content."""
        response = "```\nI can't do that\n```"
        result = extract(response, stop_reason="refusal")
        assert result.status == "refused"
        assert result.text is None

    def test_refusal_overrides_bare(self) -> None:
        """Refusal overrides bare text too."""
        response = "I can't help with that"
        result = extract(response, stop_reason="refusal")
        assert result.status == "refused"
        assert result.text is None

    def test_refusal_overrides_empty(self) -> None:
        """Refusal overrides empty response."""
        response = ""
        result = extract(response, stop_reason="refusal")
        assert result.status == "refused"
        assert result.text is None

    def test_other_stop_reasons_ignored(self) -> None:
        """Only 'refusal' stop reason is special."""
        response = "```\nContent\n```"
        result = extract(response, stop_reason="end_turn")
        assert result.status == "fenced"
        assert result.text == "Content"

    def test_crlf_normalized_to_lf_in_fenced(self) -> None:
        """CRLF line endings are normalized to LF in fenced content."""
        response = "```\r\nLine 1\r\nLine 2\r\n```"
        result = extract(response)
        assert result.status == "fenced"
        assert result.text == "Line 1\nLine 2"
        assert "\r" not in result.text

    def test_crlf_normalized_to_lf_in_bare(self) -> None:
        """CRLF line endings are normalized to LF in bare content."""
        response = "Line 1\r\nLine 2\r\n"
        result = extract(response)
        assert result.status == "bare"
        assert result.text == "Line 1\nLine 2"
        assert "\r" not in result.text

    def test_fence_with_multiple_info_variants(self) -> None:
        """Various info string formats are handled."""
        for info in ["```python", "```javascript", "```", "``` python"]:
            response = f"{info}\nContent\n```"
            result = extract(response)
            assert result.status == "fenced"
            assert result.text == "Content"

    def test_extraction_is_frozen(self) -> None:
        """Extraction objects are frozen (immutable)."""
        result = extract("test")
        try:
            result.text = "modified"
            raise AssertionError("Should not be able to modify frozen object")
        except (ValueError, AttributeError):
            pass  # Expected

    def test_none_stop_reason(self) -> None:
        """None stop_reason is valid and treated normally."""
        response = "```\nContent\n```"
        result = extract(response, stop_reason=None)
        assert result.status == "fenced"
        assert result.text == "Content"

    def test_fence_variations_backtick_tilde(self) -> None:
        """Only backticks work for fencing, not tildes."""
        response = "~~~\nContent\n~~~"
        result = extract(response)
        # Tildes are not fence markers, so this is bare text
        assert result.status == "bare"
        assert result.text == "~~~\nContent\n~~~"

    def test_mismatched_fence_count_in_line(self) -> None:
        """Fences need exactly three or more backticks."""
        # Two backticks should not be treated as fence
        response = "``\nContent\n``"
        result = extract(response)
        assert result.status == "bare"

    def test_single_line_fenced(self) -> None:
        """Single line with backticks is treated as bare text, not a valid fence."""
        response = "```single line```"
        result = extract(response)
        # This is not a valid markdown fence (fences must be on their own lines)
        assert result.status == "bare"
        assert result.text == "```single line```"

    def test_fenced_preserves_leading_interior_spaces(self) -> None:
        """Leading spaces on first line inside fence are preserved."""
        response = "```\n  Indented\n```"
        result = extract(response)
        assert result.status == "fenced"
        assert result.text == "  Indented"
