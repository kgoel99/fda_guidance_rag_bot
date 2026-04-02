#!/usr/bin/env python3
"""Phase C – Build FAISS vector index from chunks.jsonl.

Usage:
    python scripts/build_index.py                        # bge-base-en-v1.5 (fast)
    python scripts/build_index.py bge-large-en-v1.5      # bge-large
    python scripts/build_index.py bge-m3                  # bge-m3
    python scripts/build_index.py --all                   # all three models
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import orjson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.index.embed import MODEL_CATALOG, build_index  # noqa: E402

CHUNKS_PATH = ROOT / "data" / "corpus" / "chunks.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index for FDA chunks")
    parser.add_argument(
        "model",
        nargs="?",
        default="bge-base-en-v1.5",
        help=f"Embedding model key (choices: {', '.join(MODEL_CATALOG)})",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="all_models",
        help="Build indexes for all models in the catalogue",
    )
    parser.add_argument(
        "--version", type=int, default=1,
        help="Index version number (default: 1)",
    )
    args = parser.parse_args()

    if not args.all_models and args.model not in MODEL_CATALOG:
        parser.error(
            f"Unknown model '{args.model}'. "
            f"Choose from: {', '.join(MODEL_CATALOG)}"
        )

    if not CHUNKS_PATH.exists():
        print(f"ERROR: {CHUNKS_PATH} not found — run build_chunks.py first.")
        sys.exit(1)

    chunks: list[dict] = []
    with open(CHUNKS_PATH, "rb") as f:
        for line in f:
            chunks.append(orjson.loads(line))
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_PATH.name}\n")

    models = list(MODEL_CATALOG) if args.all_models else [args.model]

    for model_key in models:
        print("=" * 60)
        print(f"  Building index: {model_key}  (v{args.version})")
        print("=" * 60)
        t0 = time.perf_counter()
        _, added = build_index(chunks, model_key, version=args.version)
        elapsed = time.perf_counter() - t0
        if added:
            print(f"  Done in {elapsed:.1f}s\n")
        else:
            print()

    print("All indexes built.")


if __name__ == "__main__":
    main()
