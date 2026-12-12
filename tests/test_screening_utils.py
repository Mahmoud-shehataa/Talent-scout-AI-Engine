"""
Unit tests for the screening text/contact helpers.

These import only `agents.screening.pipeline.utils`, which depends on the Python
standard library at import time (no torch / spaCy / sentence-transformers), so
they run fast in CI without the heavy ML stack.

    pytest ai_engine/tests/test_screening_utils.py
"""

import sys
from pathlib import Path

# Make the `agents` package importable regardless of where pytest is invoked.
_ai_engine_dir = str(Path(__file__).resolve().parent.parent)
if _ai_engine_dir not in sys.path:
    sys.path.insert(0, _ai_engine_dir)

from agents.screening.pipeline.utils import (  # noqa: E402
    normalize_whitespace,
    normalize_for_matching,
    extract_emails,
    extract_phones,
    extract_urls,
    chunk_text,
)


# ── normalize_whitespace ────────────────────────────────────────────────────
def test_normalize_whitespace_collapses_and_trims():
    assert normalize_whitespace("  a   b  ") == "a b"
    assert normalize_whitespace("") == ""
    assert normalize_whitespace(None) == ""


def test_normalize_whitespace_unifies_line_endings():
    assert "\r" not in normalize_whitespace("a\r\nb")


def test_normalize_for_matching_lowercases():
    assert normalize_for_matching("  Hello   WORLD ") == "hello world"


# ── contact extraction ──────────────────────────────────────────────────────
def test_extract_emails_unique_sorted():
    text = "Reach me at b@x.com or a@x.com, again b@x.com"
    assert extract_emails(text) == ["a@x.com", "b@x.com"]


def test_extract_emails_handles_empty():
    assert extract_emails("") == []
    assert extract_emails(None) == []


def test_extract_phones_requires_min_digits():
    # 7 digits -> rejected; a full number -> kept.
    assert extract_phones("call 123 4567") == []
    phones = extract_phones("Phone: +20 100 123 4567")
    assert len(phones) == 1
    assert phones[0].startswith("+")


def test_extract_urls_finds_http_links():
    text = "See https://github.com/me and http://example.org/x)"
    urls = extract_urls(text)
    assert "https://github.com/me" in urls
    assert any(u.startswith("http://example.org/x") for u in urls)


# ── chunk_text ──────────────────────────────────────────────────────────────
def test_chunk_text_empty_returns_empty_list():
    assert chunk_text("") == []


def test_chunk_text_returns_chunks_covering_text():
    text = " ".join(f"word{i}" for i in range(1000))
    chunks = chunk_text(text, max_chars=500, overlap=50)
    assert len(chunks) >= 2
    # Each chunk respects the max size bound and exposes offsets.
    for chunk in chunks:
        assert len(chunk.text) <= 500
        assert chunk.end >= chunk.start
