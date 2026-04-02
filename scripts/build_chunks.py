#!/usr/bin/env python3
"""Phase B – Build chunks from pages.jsonl → chunks.jsonl.

Runs heading-aware chunking (with RecursiveCharacterTextSplitter fallback),
writes one JSON-Lines record per chunk, then prints verification statistics.
"""

from __future__ import annotations

import random
import statistics
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

import orjson
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ingest.chunker import chunk_document  # noqa: E402

PAGES_PATH = ROOT / "data" / "corpus" / "pages.jsonl"
CHUNKS_PATH = ROOT / "data" / "corpus" / "chunks.jsonl"


def main() -> None:
    if not PAGES_PATH.exists():
        print(f"ERROR: {PAGES_PATH} not found — run ingest_pages.py first.")
        sys.exit(1)

    # ── Load pages, group by document ───────────────────────────────
    docs: dict[str, list[dict]] = defaultdict(list)
    with open(PAGES_PATH, "rb") as f:
        for line in f:
            rec = orjson.loads(line)
            docs[rec["stable_id"]].append(rec)

    total_pages = sum(len(v) for v in docs.values())
    print(f"Loaded {total_pages} pages from {len(docs)} documents\n")

    # ── Chunk every document ────────────────────────────────────────
    all_chunks: list[dict] = []
    for stable_id in tqdm(sorted(docs), desc="Chunking documents"):
        all_chunks.extend(chunk_document(docs[stable_id]))

    # ── Write JSONL ─────────────────────────────────────────────────
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_PATH, "wb") as f:
        for ch in all_chunks:
            f.write(orjson.dumps(ch) + b"\n")

    # ── Verification: length stats ──────────────────────────────────
    lengths = [len(c["chunk_text"]) for c in all_chunks]

    print("\n" + "=" * 60)
    print("  Phase B — Chunking Checkpoint")
    print("=" * 60)
    print(f"  Documents        : {len(docs)}")
    print(f"  Total chunks     : {len(all_chunks)}")
    if lengths:
        print(f"  Chunk len  min   : {min(lengths)}")
        print(f"  Chunk len  median: {int(statistics.median(lengths))}")
        print(f"  Chunk len  max   : {max(lengths)}")
        print(f"  Chunk len  mean  : {int(statistics.mean(lengths))}")

    # ── Verification: integrity checks ──────────────────────────────
    empty_anchor = sum(1 for c in all_chunks if not c["anchor_text"].strip())
    bad_page = sum(1 for c in all_chunks if c["page_start"] > c["page_end"])

    dup_idx = 0
    by_doc: dict[str, set[int]] = defaultdict(set)
    for c in all_chunks:
        ci = c["chunk_index"]
        sid = c["stable_id"]
        if ci in by_doc[sid]:
            dup_idx += 1
        by_doc[sid].add(ci)

    has_section = sum(1 for c in all_chunks if c["section_path"])

    print(f"\n  Empty anchor_text      : {empty_anchor}")
    print(f"  Invalid page range     : {bad_page}")
    print(f"  Dup chunk_index (doc)  : {dup_idx}")
    print(f"  Chunks w/ section_path : {has_section}/{len(all_chunks)}")

    all_ok = empty_anchor == 0 and bad_page == 0 and dup_idx == 0
    print(f"  Integrity              : {'PASS' if all_ok else 'WARN — see above'}")

    # ── Spot-check 10 random chunks ─────────────────────────────────
    print("\n" + "-" * 60)
    print("  Spot-check (10 random chunks, seed=42)")
    print("-" * 60)
    rng = random.Random(42)
    samples = rng.sample(all_chunks, min(10, len(all_chunks)))
    for s in samples:
        snippet = s["chunk_text"][:200].replace("\n", " ")
        print(
            f"\n  [{s['source_filename']}  p.{s['page_start']}-{s['page_end']}"
            f"  idx={s['chunk_index']}  len={len(s['chunk_text'])}]"
        )
        if s["section_path"]:
            print(f"  section: {s['section_path'][:120]}")
        print(textwrap.fill(
            snippet, width=100,
            initial_indent="    ", subsequent_indent="    ",
        ))

    print("\n" + "=" * 60)
    print(f"  Output written to: {CHUNKS_PATH}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
