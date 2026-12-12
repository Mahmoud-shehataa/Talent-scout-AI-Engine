"""
ingest.py — Download a PDF from a signed URL and extract text + contacts.

Stateless: no DB, no persistence. Returns extracted data or raises IngestError.
"""
from __future__ import annotations

import io
import logging
import tempfile
from dataclasses import dataclass
from typing import List, Optional

import requests

from agents.screening.pipeline.utils import (
    extract_emails,
    extract_phones,
    normalize_whitespace,
    extract_urls,
    read_pdf_from_url,
)

logger = logging.getLogger(__name__)

MAX_PDF_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
DOWNLOAD_TIMEOUT_S = 30

class IngestError(Exception):
    """Raised when PDF download or parsing fails."""
    pass

@dataclass
class IngestResult:
    text: str
    email: Optional[str]
    phone: Optional[str]
    all_emails: List[str]
    all_phones: List[str]
    all_urls: List[str]


def download_and_extract(
    url: str,
    timeout: int = DOWNLOAD_TIMEOUT_S,
    max_size_bytes: int = MAX_PDF_SIZE_BYTES,
) -> IngestResult:
    """
    Download a PDF from *url*, extract text via pdfplumber, pull contacts.

    Raises IngestError on any failure (network, bad PDF, empty text).
    """
    # if not url or not url.strip():
    #     raise IngestError("Resume URL is empty")

    # # ---- download ----
    # try:
    #     resp = requests.get(url, timeout=timeout, stream=True)
    #     resp.raise_for_status()
    # except requests.exceptions.Timeout:
    #     raise IngestError(f"PDF download timed out after {timeout}s")
    # except requests.exceptions.RequestException as exc:
    #     raise IngestError(f"PDF download failed: {str(exc)[:200]}")

    # # ---- size check ----
    # content_length = resp.headers.get("content-length")
    # if content_length and int(content_length) > max_size_bytes:
    #     raise IngestError(f"PDF exceeds max size ({max_size_bytes // (1024*1024)} MB)")

    # pdf_bytes = resp.content
    # if len(pdf_bytes) > max_size_bytes:
    #     raise IngestError(f"PDF exceeds max size ({max_size_bytes // (1024*1024)} MB)")

    # if not pdf_bytes:
    #     raise IngestError("Downloaded PDF is empty (0 bytes)")

    # # ---- extract text ----
    # try:
    #     import pdfplumber  # type: ignore
    # except ImportError:
    #     raise IngestError("pdfplumber is not installed")

    # try:
    #     pages_text: list[str] = []
    #     with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
    #         for page in pdf.pages:
    #             page_text = page.extract_text() or ""
    #             pages_text.append(page_text)
    #     raw_text = "\n\n".join(pages_text)
    # except Exception as exc:
    #     raise IngestError(f"PDF parsing failed: {str(exc)[:200]}")

    # text = normalize_whitespace(raw_text)
    # if not text or len(text.strip()) < 20:
    #     raise IngestError("PDF contains no readable text (or < 20 chars)")

    # # ---- contacts ----
    # emails = extract_emails(text)
    # phones = extract_phones(text)
    
    try:
        read_result = read_pdf_from_url(url)
    except ValueError as exc:
        raise IngestError(str(exc)) from exc
    return IngestResult(
        text=read_result["text"],
        email=read_result["emails"][0] if read_result["emails"] else None,
        phone=read_result["phones"][0] if read_result["phones"] else None,
        all_emails=read_result["emails"],
        all_phones=read_result["phones"],
        all_urls=read_result["urls"],
    )

