"""Thin orchestration wrapper around the three pipeline phases.

Callable from the Streamlit app without touching the terminal scripts.
The terminal scripts (scripts/ingest_pages.py etc.) remain unchanged.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import orjson

from src.index.embed import FAISS_DIR, _artifact_paths, build_index as _build_index, index_name
from src.ingest.chunker import chunk_document
from src.ingest.extract import extract_pages

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_pdfs"
CORPUS_DIR = ROOT / "data" / "corpus"
PAGES_PATH = CORPUS_DIR / "pages.jsonl"
CHUNKS_PATH = CORPUS_DIR / "chunks.jsonl"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def classify_uploads(
    files: list[tuple[str, bytes]],
    raw_dir: Path = RAW_DIR,
) -> list[dict[str, Any]]:
    """Classify each (filename, bytes) pair as 'new', 'updated', or 'duplicate'."""
    results: list[dict[str, Any]] = []
    for filename, data in files:
        dest = raw_dir / filename
        upload_hash = _sha256_bytes(data)
        if not dest.exists():
            status = "new"
        else:
            status = "duplicate" if _sha256_file(dest) == upload_hash else "updated"
        results.append({"filename": filename, "data": data, "status": status, "dest": dest})
    return results


def save_uploads(classified: list[dict[str, Any]]) -> int:
    """Write new/updated files to raw_dir. Returns count of files written."""
    written = 0
    for item in classified:
        if item["status"] in ("new", "updated"):
            item["dest"].parent.mkdir(parents=True, exist_ok=True)
            item["dest"].write_bytes(item["data"])
            written += 1
    return written


def run_ingest(
    raw_dir: Path = RAW_DIR,
    out_path: Path = PAGES_PATH,
) -> dict[str, Any]:
    """Phase A: all PDFs in raw_dir → pages JSONL."""
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {raw_dir}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    errors: list[str] = []

    for pdf in pdfs:
        try:
            all_records.extend(extract_pages(pdf))
        except Exception as exc:
            errors.append(f"{pdf.name}: {exc}")

    with open(out_path, "wb") as f:
        for rec in all_records:
            f.write(orjson.dumps(rec) + b"\n")

    return {"pages": len(all_records), "pdfs": len(pdfs), "errors": errors}


def run_chunking(
    pages_path: Path = PAGES_PATH,
    chunks_path: Path = CHUNKS_PATH,
) -> dict[str, Any]:
    """Phase B: pages JSONL → chunks JSONL."""
    if not pages_path.exists():
        raise FileNotFoundError(f"pages.jsonl not found at {pages_path}")

    pages_by_doc: dict[str, list[dict]] = defaultdict(list)
    with open(pages_path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                pages_by_doc[rec["stable_id"]].append(rec)

    all_chunks: list[dict] = []
    for pages in pages_by_doc.values():
        all_chunks.extend(chunk_document(pages))

    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with open(chunks_path, "wb") as f:
        for chunk in all_chunks:
            f.write(orjson.dumps(chunk) + b"\n")

    return {"chunks": len(all_chunks), "docs": len(pages_by_doc)}


def run_indexing(
    chunks_path: Path = CHUNKS_PATH,
    model_key: str = "bge-base-en-v1.5",
    version: int = 1,
) -> dict[str, Any]:
    """Phase C: chunks JSONL → FAISS index (always rebuilds)."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"chunks.jsonl not found at {chunks_path}")

    chunks: list[dict] = []
    with open(chunks_path) as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))

    # Remove stale artifacts so build_index always rebuilds rather than skipping
    name = index_name(model_key, version)
    for p in _artifact_paths(name, FAISS_DIR):
        if p.exists():
            p.unlink()

    index, _ = _build_index(chunks, model_key, version)
    return {"indexed": index.ntotal, "model": model_key}
