#!/usr/bin/env python3
"""Evaluate Recall@5 for BM25, FAISS, and FAISS + rerank retrieval."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.index.bm25_baseline import build_bm25_index  # noqa: E402
from src.index.embed import MODEL_CATALOG, load_index  # noqa: E402
from src.rag.rerank import RERANKER_CATALOG, Reranker, retrieve_and_rerank  # noqa: E402

CHUNKS_PATH = ROOT / "data" / "corpus" / "chunks.jsonl"
PAGES_PATH = ROOT / "data" / "corpus" / "pages.jsonl"
EVAL_SET_PATH = ROOT / "eval" / "eval_set.json"
RESULTS_DIR = ROOT / "eval" / "results"
DEFAULT_TOP_K = 5
DEFAULT_RETRIEVE_K = 100


def load_chunks(path: Path) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def load_eval_questions(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        payload = json.load(f)
    return payload["questions"]


def matches_relevant_doc(source_filename: str, relevant_docs: list[str]) -> bool:
    source_lower = source_filename.lower()
    return any(doc.lower() in source_lower for doc in relevant_docs)


def top_result_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        metadata = result["metadata"]
        rows.append({
            "rank": result["rank"],
            "source_filename": metadata.get("source_filename", ""),
            "page_start": metadata.get("page_start"),
            "page_end": metadata.get("page_end"),
            "score": extract_score(result),
        })
    return rows


def extract_score(result: dict[str, Any]) -> float | None:
    for key in ("bm25_score", "rerank_score", "faiss_score"):
        if key in result:
            return float(result[key])
    return None


def semantic_search(
    query: str,
    top_k: int,
    faiss_index: Any,
    documents: list[str],
    metadatas: list[dict[str, Any]],
    embedder: Any,
) -> list[dict[str, Any]]:
    query_vec = np.asarray(embedder.embed_query(query), dtype=np.float32).reshape(1, -1)
    distances, indices = faiss_index.search(np.ascontiguousarray(query_vec), top_k)

    results: list[dict[str, Any]] = []
    for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        if idx < 0:
            continue
        results.append({
            "document": documents[idx],
            "metadata": metadatas[idx],
            "faiss_score": float(score),
            "rank": rank,
        })

    return results


def evaluate_strategy(
    label: str,
    questions: list[dict[str, Any]],
    retrieve_fn: Any,
) -> dict[str, Any]:
    total_in_scope = sum(1 for q in questions if q.get("expect_found", True))
    hits = 0
    question_results: list[dict[str, Any]] = []

    for question in questions:
        qid = question["id"]
        query = question["query"]
        expect_found = question.get("expect_found", True)
        relevant_docs = question.get("relevant_docs", [])
        results = retrieve_fn(query)

        matched = False
        matched_filenames: list[str] = []
        if expect_found and relevant_docs:
            for result in results:
                source_filename = result["metadata"].get("source_filename", "")
                if matches_relevant_doc(source_filename, relevant_docs):
                    matched = True
                    matched_filenames.append(source_filename)

        if expect_found and matched:
            hits += 1

        question_results.append({
            "id": qid,
            "query": query,
            "expect_found": expect_found,
            "relevant_docs": relevant_docs,
            "matched": matched,
            "matched_filenames": matched_filenames,
            "top_results": top_result_rows(results),
        })

    recall = hits / total_in_scope if total_in_scope else 0.0
    return {
        "label": label,
        "hits": hits,
        "total_in_scope": total_in_scope,
        "recall_at_5": recall,
        "questions": question_results,
    }


def print_summary(strategies: list[dict[str, Any]]) -> None:
    print("\nRecall@5 Summary")
    print("-" * 60)
    print(f"{'Strategy':32} {'Recall@5':>10} {'Hits':>12}")
    print("-" * 60)
    for strategy in strategies:
        hits = f"{strategy['hits']}/{strategy['total_in_scope']}"
        print(
            f"{strategy['label']:32} "
            f"{strategy['recall_at_5']:>10.2%} "
            f"{hits:>12}"
        )
    print("-" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval Recall@5 on FDA eval set")
    parser.add_argument("--embedder", default="bge-base-en-v1.5", help="Embedding model key")
    parser.add_argument(
        "--reranker",
        default="bge-reranker-v2-m3",
        help="Cross-encoder reranker key",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-k to evaluate")
    parser.add_argument(
        "--retrieve-k",
        type=int,
        default=DEFAULT_RETRIEVE_K,
        help="FAISS candidate depth before reranking",
    )
    args = parser.parse_args()

    if args.embedder not in MODEL_CATALOG:
        parser.error(f"Unknown embedder '{args.embedder}'. Choose from: {list(MODEL_CATALOG)}")
    if args.reranker not in RERANKER_CATALOG:
        parser.error(f"Unknown reranker '{args.reranker}'. Choose from: {list(RERANKER_CATALOG)}")

    if not CHUNKS_PATH.exists():
        print(f"ERROR: {CHUNKS_PATH} not found. Run the corpus pipeline first.")
        sys.exit(1)
    if not EVAL_SET_PATH.exists():
        print(f"ERROR: {EVAL_SET_PATH} not found.")
        sys.exit(1)

    chunks = load_chunks(CHUNKS_PATH)
    questions = load_eval_questions(EVAL_SET_PATH)

    print(f"Loaded {len(chunks)} chunks from {CHUNKS_PATH}")
    print(f"Loaded {len(questions)} eval questions from {EVAL_SET_PATH}")

    # BM25 baseline uses the same heading-aware chunks but with plain keyword
    # matching (no embeddings, no reranking). This represents the keyword
    # search baseline before embedding/reranking optimisation.
    bm25 = build_bm25_index(chunks)

    try:
        faiss_index, documents, metadatas, embedder = load_index(args.embedder)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        print("Run `python scripts/build_index.py` after the ingestion pipeline finishes.")
        sys.exit(1)

    reranker = Reranker(args.reranker)

    strategies = [
        evaluate_strategy(
            "BM25 baseline",
            questions,
            lambda query: bm25.search(query, top_k=args.top_k),
        ),
        evaluate_strategy(
            "FAISS semantic",
            questions,
            lambda query: semantic_search(
                query,
                args.top_k,
                faiss_index,
                documents,
                metadatas,
                embedder,
            ),
        ),
        evaluate_strategy(
            "FAISS + rerank",
            questions,
            lambda query: retrieve_and_rerank(
                query,
                faiss_index,
                documents,
                metadatas,
                embedder,
                reranker,
                retrieve_k=args.retrieve_k,
                rerank_n=args.top_k,
            ).results,
        ),
    ]

    print_summary(strategies)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"retrieval_eval_{timestamp}.json"
    payload = {
        "timestamp": timestamp,
        "embedder": args.embedder,
        "reranker": args.reranker,
        "top_k": args.top_k,
        "retrieve_k": args.retrieve_k,
        "chunks_path": str(CHUNKS_PATH),
        "eval_set_path": str(EVAL_SET_PATH),
        "strategies": strategies,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
