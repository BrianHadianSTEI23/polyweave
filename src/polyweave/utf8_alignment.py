"""UTF-8 character-to-byte and byte-to-character offset alignment utilities.

Essential for byte-level models (BLT / LC-HBLT) where dynamic patch boundaries
operate on UTF-8 byte indices while linguistic and pragmatic annotations are
authored over Unicode character spans—especially when text includes multibyte
UTF-8 characters (em-dashes, smart quotes, ellipses, diacritics, or non-Latin scripts).
"""

from __future__ import annotations

from .schema import MarkerSpan


def byte_length(text: str) -> int:
    """Return the exact UTF-8 byte length of a Unicode string."""
    return len(text.encode("utf-8"))


def count_multibyte_chars(text: str) -> int:
    """Count Unicode code points whose UTF-8 encoding requires > 1 byte."""
    return sum(1 for ch in text if len(ch.encode("utf-8")) > 1)


def build_char_to_byte_map(text: str) -> list[int]:
    """Build a mapping `offsets[i]` = UTF-8 byte index where character `i` begins.

    The returned list has length `len(text) + 1`, with `offsets[len(text)] == byte_length(text)`.
    """
    offsets: list[int] = [0] * (len(text) + 1)
    cursor = 0
    for idx, ch in enumerate(text):
        offsets[idx] = cursor
        cursor += len(ch.encode("utf-8"))
    offsets[len(text)] = cursor
    return offsets


def build_byte_to_char_map(text: str) -> list[int | None]:
    """Build a mapping `char_idx[b]` = Unicode character index at valid UTF-8 boundary `b`.

    Continuation bytes inside multibyte code points map to `None`.
    The returned list has length `byte_length(text) + 1`, with the terminal entry
    mapping `byte_length(text) -> len(text)`.
    """
    total_bytes = byte_length(text)
    mapping: list[int | None] = [None] * (total_bytes + 1)
    cursor = 0
    for idx, ch in enumerate(text):
        mapping[cursor] = idx
        cursor += len(ch.encode("utf-8"))
    mapping[total_bytes] = len(text)
    return mapping


def char_span_to_byte_span(text: str, char_start: int, char_end: int) -> tuple[int, int]:
    """Convert a half-open Unicode character span `[char_start, char_end)` to UTF-8 byte offsets."""
    if char_start < 0 or char_end < char_start or char_end > len(text):
        raise ValueError(
            f"Invalid character span [{char_start}, {char_end}) for text of length {len(text)}"
        )
    c2b = build_char_to_byte_map(text)
    return c2b[char_start], c2b[char_end]


def byte_span_to_char_span(text: str, byte_start: int, byte_end: int) -> tuple[int, int]:
    """Convert a half-open UTF-8 byte span `[byte_start, byte_end)` to Unicode character offsets.

    Raises `ValueError` if either offset is out of range or falls mid-codepoint.
    """
    total_bytes = byte_length(text)
    if byte_start < 0 or byte_end < byte_start or byte_end > total_bytes:
        raise ValueError(
            f"Invalid UTF-8 byte span [{byte_start}, {byte_end}) for byte length {total_bytes}"
        )
    b2c = build_byte_to_char_map(text)
    c_start = b2c[byte_start]
    c_end = b2c[byte_end]
    if c_start is None or c_end is None:
        raise ValueError(
            f"Byte span [{byte_start}, {byte_end}) does not align to valid UTF-8 codepoint boundaries"
        )
    return c_start, c_end


def find_substring_span(
    text: str,
    substring: str,
    label: str,
    occurrence: int = 0,
) -> MarkerSpan:
    """Locate the `occurrence`-th match of `substring` in `text` and return a byte-aligned MarkerSpan."""
    if not substring:
        raise ValueError("substring must be non-empty")
    start = -1
    search_from = 0
    for _ in range(occurrence + 1):
        start = text.find(substring, search_from)
        if start == -1:
            raise ValueError(
                f"Substring {substring!r} (occurrence {occurrence}) not found in text"
            )
        search_from = start + 1
    end = start + len(substring)
    b_start, b_end = char_span_to_byte_span(text, start, end)
    return MarkerSpan(
        label=label,
        text=substring,
        char_start=start,
        char_end=end,
        byte_start=b_start,
        byte_end=b_end,
    )


def verify_marker_span(text: str, span: MarkerSpan) -> list[str]:
    """Verify exact character and UTF-8 byte alignment for a `MarkerSpan`.

    Returns a list of error strings (empty if valid).
    """
    errors: list[str] = []
    if not span.label.strip():
        errors.append("MarkerSpan has empty label")
    if span.char_start < 0 or span.char_end <= span.char_start or span.char_end > len(text):
        errors.append(
            f"MarkerSpan '{span.label}' has out-of-range char span "
            f"[{span.char_start}, {span.char_end}) for text length {len(text)}"
        )
        return errors

    expected_char_slice = text[span.char_start : span.char_end]
    if expected_char_slice != span.text:
        errors.append(
            f"MarkerSpan '{span.label}' char slice {expected_char_slice!r} != span.text {span.text!r}"
        )

    expected_b_start, expected_b_end = char_span_to_byte_span(
        text, span.char_start, span.char_end
    )
    if (span.byte_start, span.byte_end) != (expected_b_start, expected_b_end):
        errors.append(
            f"MarkerSpan '{span.label}' byte span [{span.byte_start}, {span.byte_end}) "
            f"!= expected UTF-8 byte span [{expected_b_start}, {expected_b_end})"
        )
        return errors

    raw_bytes = text.encode("utf-8")
    try:
        decoded = raw_bytes[span.byte_start : span.byte_end].decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(
            f"MarkerSpan '{span.label}' byte slice [{span.byte_start}, {span.byte_end}) "
            f"is not valid UTF-8: {exc}"
        )
        return errors

    if decoded != span.text:
        errors.append(
            f"MarkerSpan '{span.label}' decoded UTF-8 slice {decoded!r} != span.text {span.text!r}"
        )
    return errors
