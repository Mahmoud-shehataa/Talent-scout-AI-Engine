"""
utils.py — Text normalization, contact extraction, PDF reading helpers.

Ported from talent-scout-screening/core/utils.py into ai_engine agent.
No external DB or UI dependencies.
"""

from __future__ import annotations

import json
import logging
import os
import io
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# from ai_engine.agents.screening.ingest import IngestError



# -----------------------------
# Logging
# -----------------------------


def get_logger(name: str = "screening_agent", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        logger.setLevel(level)
        return logger

    logger.setLevel(level)
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


LOGGER = get_logger()


# -----------------------------
# Text normalization
# -----------------------------

_WS_RE = re.compile(r"[ \t]+")
_LINES_RE = re.compile(r"\n{3,}")
_NON_PRINTABLE_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")

MAX_PDF_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
DOWNLOAD_TIMEOUT_S = 30

def normalize_whitespace(text: str) -> str:
    if not text:
        return ""
    text = _NON_PRINTABLE_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = _LINES_RE.sub("\n\n", text)
    return text.strip()


def normalize_for_matching(text: str) -> str:
    return normalize_whitespace(text).lower()


# -----------------------------
# Chunking helpers
# -----------------------------


@dataclass(frozen=True)
class TextChunk:
    text: str
    start: int
    end: int


def chunk_text(
    text: str,
    max_chars: int = 2000,
    overlap: int = 200,
    respect_sentence_boundaries: bool = True,
) -> List[TextChunk]:
    text = normalize_whitespace(text)
    if not text:
        return []

    max_chars = int(max(200, max_chars))
    overlap = int(max(0, min(overlap, max_chars - 50)))

    chunks: List[TextChunk] = []
    i = 0
    n = len(text)

    while i < n:
        j = min(n, i + max_chars)
        if respect_sentence_boundaries and j < n:
            window = text[i:j]
            boundary = max(window.rfind(". "), window.rfind("! "), window.rfind("? "), window.rfind("\n"))
            if boundary > max(100, int(0.6 * max_chars)):
                j = i + boundary + 1

        chunk = text[i:j].strip()
        if chunk:
            chunks.append(TextChunk(text=chunk, start=i, end=j))

        if j == n:
            break
        i = max(0, j - overlap)

    return chunks


# -----------------------------
# File reading
# -----------------------------


def read_pdf(path: str | Path, max_pages: Optional[int] = None) -> str:
    p = Path(path)
    try:
        import pdfplumber  # type: ignore
    except Exception:
        raise ImportError(
            "PDF reading requires 'pdfplumber'. Install with: pip install pdfplumber"
        )

    texts: List[str] = []
    with pdfplumber.open(str(p)) as pdf:
        pages = pdf.pages[: max_pages or len(pdf.pages)]
        for pg in pages:
            texts.append(pg.extract_text() or "")
    return normalize_whitespace("\n\n".join(texts))

def read_pdf_from_url(
    url: str,
    timeout: int = DOWNLOAD_TIMEOUT_S,
    max_size_bytes: int = MAX_PDF_SIZE_BYTES,
) -> str:
    """
    Download a PDF from *url*, extract text via pdfplumber, pull contacts.

    Raises IngestError on any failure (network, bad PDF, empty text).
    """
    url = str(url)
    if not url or not url.strip():
        raise ValueError("Resume URL is empty")

    # ---- download ----
    try:
        import requests
        resp = requests.get(url, timeout=timeout, stream=True)
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        raise ValueError(f"PDF download timed out after {timeout}s")
    except requests.exceptions.RequestException as exc:
        raise ValueError(f"PDF download failed: {str(exc)[:200]}")

    # ---- size check ----
    content_length = resp.headers.get("content-length")
    if content_length and int(content_length) > max_size_bytes:
        raise ValueError(f"PDF exceeds max size ({max_size_bytes // (1024*1024)} MB)")

    pdf_bytes = resp.content
    if len(pdf_bytes) > max_size_bytes:
        raise ValueError(f"PDF exceeds max size ({max_size_bytes // (1024*1024)} MB)")

    if not pdf_bytes:
        raise ValueError("Downloaded PDF is empty (0 bytes)")

    # ---- extract text ----
    try:
        import pdfplumber  # type: ignore
    except ImportError:
        raise ValueError("pdfplumber is not installed")

    try:
        pages_text: list[str] = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                pages_text.append(page_text)
        raw_text = "\n\n".join(pages_text)
    except Exception as exc:
        raise ValueError(f"PDF parsing failed: {str(exc)[:200]}")

    text = normalize_whitespace(raw_text)
    if not text or len(text.strip()) < 20:
        raise ValueError("PDF contains no readable text (or < 20 chars)")
    emails = extract_emails(text)
    phones = extract_phones(text)
    urls = extract_urls(text)
    return {
        "emails": emails,
        "phones": phones,
        "urls": urls,
        "text": text,
    }
# -----------------------------
# Contact extraction
# -----------------------------

_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-]?)?\d{3,4}[\s\-]?\d{3,4}(?!\w)"
)
_URL_RE = re.compile(r"\bhttps?://[^\s)>\]]+\b", re.IGNORECASE)


def extract_emails(text: str) -> List[str]:
    text = text or ""
    return sorted(set(_EMAIL_RE.findall(text)))


def extract_urls(text: str) -> List[str]:
    text = text or ""
    return sorted(set(_URL_RE.findall(text)))


def extract_phones(text: str) -> List[str]:
    text = text or ""
    phones = set()
    for m in _PHONE_RE.finditer(text):
        s = re.sub(r"[^\d+]", "", m.group(0))
        digits = re.sub(r"\D", "", s)
        if len(digits) >= 8:
            phones.add(s)
    return sorted(phones)
