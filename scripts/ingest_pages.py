#!/usr/bin/env python3
"""Phase A – Ingest FDA guidance PDFs into data/corpus/pages.jsonl.

Runs PyMuPDF extraction with deterministic canonicalization, writes one
JSON-Lines record per page, then prints verification stats.
"""

from __future__ import annotations

import random
import sys
import textwrap
from pathlib import Path

import orjson
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ingest.extract import extract_pages  # noqa: E402

RAW_DIR = ROOT / "data" / "raw_pdfs"
OUT_PATH = ROOT / "data" / "corpus" / "pages.jsonl"


def main() -> None:
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"ERROR: no PDFs found in {RAW_DIR}")
        sys.exit(1)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    errors: list[str] = []

    for pdf in tqdm(pdfs, desc="Extracting pages"):
        try:
            records = extract_pages(pdf)
            all_records.extend(records)
        except Exception as exc:
            errors.append(f"{pdf.name}: {exc}")

    with open(OUT_PATH, "wb") as f:
        for rec in all_records:
            f.write(orjson.dumps(rec) + b"\n")

    # ── Verification ────────────────────────────────────────────────────
    total_pdfs = len(pdfs)
    total_pages = len(all_records)
    empty_pages = sum(
        1 for r in all_records if len(r["page_text"].strip()) == 0
    )
    empty_pct = (empty_pages / total_pages * 100) if total_pages else 0

    print("\n" + "=" * 60)
    print("  Phase A — Ingestion Checkpoint")
    print("=" * 60)
    print(f"  PDFs found       : {total_pdfs}")
    print(f"  PDFs with errors  : {len(errors)}")
    print(f"  Total pages       : {total_pages}")
    print(f"  Empty pages       : {empty_pages}  ({empty_pct:.1f}%)")
    verdict = "PASS" if empty_pct < 10 else "WARN"
    print(f"  Empty-page target : <10%  → {verdict}")

    if errors:
        print("\n  Errors:")
        for e in errors:
            print(f"    • {e}")

    # ── Sample 5 random pages ───────────────────────────────────────────
    print("\n" + "-" * 60)
    print("  Sample pages (5 random)")
    print("-" * 60)
    seed = 42
    rng = random.Random(seed)
    samples = rng.sample(all_records, min(5, len(all_records)))
    for s in samples:
        snippet = s["page_text"][:300].replace("\n", " ")
        print(f"\n  [{s['source_filename']}  p.{s['page_num']}]")
        print(textwrap.fill(
            snippet, width=100, initial_indent="    ", subsequent_indent="    ",
        ))

    print("\n" + "=" * 60)
    print(f"  Output written to: {OUT_PATH}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
