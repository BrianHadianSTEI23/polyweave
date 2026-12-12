"""Tests for UTF-8 character-to-byte offset alignment, including multibyte Indonesian/English text."""

from __future__ import annotations

from pathlib import Path
import pytest

from polyweave.dataset import load_jsonl_records
from polyweave.schema import MarkerSpan
from polyweave.utf8_alignment import (
    byte_length,
    byte_span_to_char_span,
    char_span_to_byte_span,
    count_multibyte_chars,
    find_substring_span,
    verify_marker_span,
)

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed" / "id_en_pragmatic_seed.jsonl"


def test_multibyte_indonesian_punctuation_and_diacritics() -> None:
    # Em-dash '—' (3 bytes), curly quotes '“'/'”' (3 bytes each), 'é' (2 bytes), ellipsis '…' (3 bytes)
    text = "Mohon maaf, Bu — berkas “résumé” belum bisa saya kirim hari ini…"
    assert count_multibyte_chars(text) == 6
    assert byte_length(text) > len(text)

    span = find_substring_span(text, "belum bisa", label="negation_mitigated")
    assert span.char_start < span.byte_start
    assert span.byte_start - span.char_start == 8  # '—'(+2), '“'(+2), 'é'(+1), 'é'(+1), '”'(+2)
    # Actually verify round-trip exactness directly
    b_slice = text.encode("utf-8")[span.byte_start : span.byte_end].decode("utf-8")
    assert b_slice == "belum bisa"
    assert byte_span_to_char_span(text, span.byte_start, span.byte_end) == (
        span.char_start,
        span.char_end,
    )
    assert verify_marker_span(text, span) == []


def test_four_byte_utf8_and_non_latin_script_alignment() -> None:
    text = "Halo 👋 — silakan cek bagian «café» sebelum pukul 17.00."
    span = find_substring_span(text, "sebelum pukul 17.00", label="temporal_scope")
    assert verify_marker_span(text, span) == []
    c_start, c_end = byte_span_to_char_span(text, span.byte_start, span.byte_end)
    assert text[c_start:c_end] == "sebelum pukul 17.00"


def test_mid_codepoint_byte_offset_rejected() -> None:
    text = "A—B"  # 'A' at byte 0, '—' at bytes 1..4, 'B' at byte 4
    assert char_span_to_byte_span(text, 1, 2) == (1, 4)
    with pytest.raises(ValueError, match="valid UTF-8 codepoint boundaries"):
        byte_span_to_char_span(text, 2, 4)


def test_verify_marker_span_catches_stale_byte_offsets() -> None:
    text = "Maaf ya — saya tidak bisa ikut."
    good = find_substring_span(text, "tidak bisa", label="negation")
    # Deliberately set byte offsets equal to char offsets (broken on multibyte '—')
    bad = MarkerSpan(
        label=good.label,
        text=good.text,
        char_start=good.char_start,
        char_end=good.char_end,
        byte_start=good.char_start,
        byte_end=good.char_end,
    )
    errors = verify_marker_span(text, bad)
    assert len(errors) >= 1
    assert "byte span" in errors[0]


def test_all_seed_marker_spans_pass_utf8_alignment() -> None:
    records = load_jsonl_records(SEED_PATH)
    multibyte_records = [r for r in records if count_multibyte_chars(r.text) > 0]
    assert len(multibyte_records) >= 8, "Seed dataset should exercise multibyte UTF-8 text"

    total_spans = 0
    for rec in records:
        for span in rec.pragmatic_annotations.marker_spans:
            total_spans += 1
            errors = verify_marker_span(rec.text, span)
            assert errors == [], f"{rec.record_id} span alignment error: {errors}"
    assert total_spans >= 24
