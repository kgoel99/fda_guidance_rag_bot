#!/usr/bin/env python3
"""Phase D – Test retrieve → rerank pipeline.

Runs 10 representative FDA queries, prints before/after top-5
comparisons, and reports latency stats.

Usage:
    python scripts/test_rerank.py
    python scripts/test_rerank.py --reranker bge-reranker-base
    python scripts/test_rerank.py --embedder bge-large-en-v1.5 --reranker bge-reranker-v2-m3
"""

from __future__ import annotations

import argparse
import statistics
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.index.embed import (  # noqa: E402
    MODEL_CATALOG,
    load_index,
    search_index,
)
from src.rag.rerank import (  # noqa: E402
    RERANKER_CATALOG,
    Reranker,
    retrieve_and_rerank,
)

# ── 10 representative FDA queries ──────────────────────────────────────

QUERIES = [
    "510(k) substantial equivalence",
    "biocompatibility testing requirements ISO 10993",
    "software as a medical device classification",
    "clinical trial informed consent requirements",
    "cybersecurity premarket submission requirements",
    "quality system regulation design controls",
    "real world evidence for medical devices",
    "predicate device comparison in premarket notification",
    "human factors usability engineering",
    "emergency use authorization transition plan",
]

RETRIEVE_K = 50
RERANK_N = 5


def _snippet(text: str, width: int = 100) -> str:
    s = text[:180].replace("\n", " ")
    return textwrap.shorten(s, width=width, placeholder=" …")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test retrieve → rerank pipeline")
    parser.add_argument(
        "--embedder", default="bge-base-en-v1.5",
        help=f"Bi-encoder model key ({', '.join(MODEL_CATALOG)})",
    )
    parser.add_argument(
        "--reranker", default="bge-reranker-v2-m3",
        help=f"CrossEncoder model key ({', '.join(RERANKER_CATALOG)})",
    )
    args = parser.parse_args()

    try:
        faiss_index, documents, metadatas, embedder = load_index(args.embedder)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    print(f"Index : {faiss_index.ntotal} chunks")
    print(f"Loading bi-encoder   : {args.embedder}")
    print(f"Loading cross-encoder: {args.reranker}")
    reranker = Reranker(args.reranker)

    retrieval_times: list[float] = []
    rerank_times: list[float] = []

    for qi, query in enumerate(QUERIES, start=1):
        rr = retrieve_and_rerank(
            query,
            faiss_index,
            documents,
            metadatas,
            embedder,
            reranker,
            retrieve_k=RETRIEVE_K,
            rerank_n=RERANK_N,
        )
        retrieval_times.append(rr.retrieval_ms)
        rerank_times.append(rr.rerank_ms)

        qvec = embedder.embed_query(query)
        raw_scores, raw_indices = search_index(qvec, faiss_index, RERANK_N)

        print(f"\n{'='*80}")
        print(f"  Q{qi}: \"{query}\"")
        print(f"  retrieval: {rr.retrieval_ms:.0f}ms  |  rerank: {rr.rerank_ms:.0f}ms  |  total: {rr.total_ms:.0f}ms")
        print(f"{'='*80}")

        print(f"\n  BEFORE rerank (FAISS inner-product top-{RERANK_N}):")
        for i, (score, idx) in enumerate(zip(raw_scores[0], raw_indices[0]), start=1):
            if idx < 0:
                continue
            m = metadatas[idx]
            print(
                f"    [{i}] score={score:.4f}  "
                f"{m['source_filename']}  p.{m['page_start']}-{m['page_end']}"
            )
            print(f"        {_snippet(documents[idx])}")

        print(f"\n  AFTER rerank (CrossEncoder top-{RERANK_N}):")
        for r in rr.results:
            m = r["metadata"]
            print(
                f"    [{r['rank']}] score={r['rerank_score']:.4f}  "
                f"(was FAISS #{r['faiss_rank']}, score={r['faiss_score']:.4f})  "
                f"{m['source_filename']}  p.{m['page_start']}-{m['page_end']}"
            )
            print(f"        {_snippet(r['document'])}")

    print(f"\n{'='*80}")
    print("  Latency Summary (over 10 queries)")
    print(f"{'='*80}")
    print(f"  Retrieval (embed+faiss):")
    print(f"    min={min(retrieval_times):.0f}ms  "
          f"median={statistics.median(retrieval_times):.0f}ms  "
          f"max={max(retrieval_times):.0f}ms  "
          f"mean={statistics.mean(retrieval_times):.0f}ms")
    print(f"  Rerank (CrossEncoder, K={RETRIEVE_K}):")
    print(f"    min={min(rerank_times):.0f}ms  "
          f"median={statistics.median(rerank_times):.0f}ms  "
          f"max={max(rerank_times):.0f}ms  "
          f"mean={statistics.mean(rerank_times):.0f}ms")
    total = [a + b for a, b in zip(retrieval_times, rerank_times)]
    print(f"  Total:")
    print(f"    min={min(total):.0f}ms  "
          f"median={statistics.median(total):.0f}ms  "
          f"max={max(total):.0f}ms  "
          f"mean={statistics.mean(total):.0f}ms")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
