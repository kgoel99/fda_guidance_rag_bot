"""Extract per-page text from FDA guidance PDFs and produce corpus records."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF


# ── Canonicalization ────────────────────────────────────────────────────────

def canonicalize(text: str) -> str:
    """Deterministic text normalization so page hashes are stable across runs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    # 3+ blank lines → 2 blank lines  (4+ consecutive \n → 3 \n)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text


# ── Hashing helpers ─────────────────────────────────────────────────────────

def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def make_stable_id(filename: str) -> str:
    """Hash of normalized filename — stable across re-downloads of the same doc."""
    return sha256_hex(filename.strip().lower())


def make_version_id(pdf_bytes: bytes) -> str:
    """Hash of the raw PDF bytes — changes when the file content is updated."""
    return sha256_hex(pdf_bytes)


# ── Per-PDF extraction ──────────────────────────────────────────────────────

def extract_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Return one record per page for a single PDF."""
    pdf_bytes = pdf_path.read_bytes()
    filename = pdf_path.name  
    stable_id = make_stable_id(filename)
    version_id = make_version_id(pdf_bytes)

    records: list[dict[str, Any]] = []
    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            page_text = canonicalize(raw_text)

            records.append({
                "stable_id": stable_id,
                "version_id": version_id,
                "source_filename": filename,
                "source_url": "",
                "title": "",
                "published_date": "",
                "page_num": page_num,
                "page_text": page_text,
                "page_text_sha256": sha256_hex(page_text),
                "extractor": "pymupdf",
                "extractor_version": fitz.version[0],
            })

    return records
