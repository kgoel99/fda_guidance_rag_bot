"""BM25 keyword-search baseline over FDA corpus chunks."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_BM25_PATH = ROOT / "data" / "faiss" / "bm25_index.pkl"


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class BM25Index:
    """Simple BM25 wrapper built over chunk_text values."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.tokenized_corpus = [_tokenize(c.get("chunk_text", "")) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return the top-k BM25 matches for *query*."""
        if top_k <= 0 or not self.chunks:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )[: min(top_k, len(scores))]

        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            chunk = self.chunks[idx]
            metadata = {k: v for k, v in chunk.items() if k != "chunk_text"}
            results.append({
                "document": chunk.get("chunk_text", ""),
                "metadata": metadata,
                "bm25_score": float(scores[idx]),
                "rank": rank,
            })

        return results


def build_bm25_index(chunks: list[dict[str, Any]]) -> BM25Index:
    """Convenience constructor for the BM25 baseline."""
    return BM25Index(chunks)


def save_bm25_index(
    index: BM25Index,
    path: Path | None = None,
) -> Path:
    """Persist the BM25 index payload with pickle."""
    out_path = path or DEFAULT_BM25_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"chunks": index.chunks}
    with open(out_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out_path


def load_bm25_index(path: Path | None = None) -> BM25Index:
    """Load a pickled BM25 index payload and rebuild the index."""
    in_path = path or DEFAULT_BM25_PATH
    with open(in_path, "rb") as f:
        payload = pickle.load(f)
    return BM25Index(payload["chunks"])
