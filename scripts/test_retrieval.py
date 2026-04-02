#!/usr/bin/env python3
"""Phase C – Test retrieval from FAISS (verifies indexing + persistence).

Usage:
    python scripts/test_retrieval.py                       # bge-base-en-v1.5
    python scripts/test_retrieval.py bge-large-en-v1.5     # bge-large
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.index.embed import (  # noqa: E402
    FAISS_DIR,
    MODEL_CATALOG,
    index_name,
    load_index,
    search_index,
)

QUERY = "510(k) substantial equivalence"
N_RESULTS = 5
REQUIRED_META = {
    "stable_id", "version_id", "source_filename",
    "page_start", "page_end", "chunk_index",
    "anchor_text", "anchor_sha256", "section_path",
}


def main() -> None:
    model_key = sys.argv[1] if len(sys.argv) > 1 else "bge-base-en-v1.5"
    if model_key not in MODEL_CATALOG:
        print(f"Unknown model '{model_key}'. Choose from: {list(MODEL_CATALOG)}")
        sys.exit(1)

    idx_name = index_name(model_key)
    print(f"FAISS dir: {FAISS_DIR}")
    print(f"Index name: {idx_name}\n")

    try:
        faiss_index, documents, metadatas, emb = load_index(model_key)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    print(f"Index '{idx_name}' — {faiss_index.ntotal} chunks\n")

    query_vec = emb.embed_query(QUERY)
    distances, indices = search_index(query_vec, faiss_index, N_RESULTS)

    print(f'Query: "{QUERY}"')
    print(f"Top {N_RESULTS} results:\n")
    print("-" * 70)

    hits = 0
    first_meta = None
    for i, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        if idx < 0:
            continue
        doc = documents[idx]
        meta = metadatas[idx]
        if first_meta is None:
            first_meta = meta
        hits += 1
        print(f"  [{i}]  inner product = {dist:.4f}")
        print(f"       file       : {meta['source_filename']}")
        print(f"       pages      : {meta['page_start']}–{meta['page_end']}")
        print(f"       section    : {meta.get('section_path', '')[:100]}")
        print(f"       chunk_idx  : {meta['chunk_index']}")
        snippet = doc[:220].replace("\n", " ")
        print(f"       text       : {snippet} …")
        print()

    if hits == 0 or first_meta is None:
        print("No retrieval results returned.")
        sys.exit(1)

    present = REQUIRED_META & set(first_meta.keys())
    missing = REQUIRED_META - present
    print("-" * 70)
    print(f"  Metadata fields : {len(present)}/{len(REQUIRED_META)} present")
    if missing:
        print(f"  MISSING         : {missing}")
    else:
        print("  All required metadata fields present — PASS")
    print("-" * 70)

    print(
        "\n  (This script is a fresh Python process — if results appear,\n"
        "   FAISS persistence is confirmed.)\n"
    )


if __name__ == "__main__":
    main()
