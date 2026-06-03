"""Phase D – CrossEncoder reranking: retrieve K from FAISS, rerank, keep top N.

Flow
----
1. Embed the query with the bi-encoder (Phase C ``Embedder``).
2. Retrieve *K* candidates from FAISS (fast vector search).
3. Score every (query, passage) pair with a CrossEncoder.
4. Sort by CrossEncoder score descending, keep top *N*.

The CrossEncoder sees the full query+passage jointly, so it produces
much more accurate relevance scores than cosine distance alone — at
the cost of being O(K) instead of O(1).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import faiss
import numpy as np
from sentence_transformers import CrossEncoder

from src.index.embed import Embedder

# ── Reranker model catalogue ───────────────────────────────────────────

RERANKER_CATALOG: dict[str, dict[str, str]] = {
    "ms-marco-MiniLM-L-6-v2": {
        "hf_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    },
    "bge-reranker-base": {
        "hf_name": "BAAI/bge-reranker-base",
    },
    "bge-reranker-v2-m3": {
        "hf_name": "BAAI/bge-reranker-v2-m3",
    },
}

DEFAULT_RETRIEVE_K = 50
DEFAULT_RERANK_N = 5

# ── Reranker wrapper ───────────────────────────────────────────────────


class Reranker:
    """Wraps a ``CrossEncoder`` model for passage reranking."""

    def __init__(self, model_key: str) -> None:
        if model_key not in RERANKER_CATALOG:
            raise ValueError(
                f"Unknown reranker '{model_key}'. "
                f"Choose from: {list(RERANKER_CATALOG)}"
            )
        cfg = RERANKER_CATALOG[model_key]
        self.model_key = model_key
        self.hf_name = cfg["hf_name"]
        self.model = CrossEncoder(self.hf_name)

    def score(
        self, query: str, passages: list[str],
    ) -> list[float]:
        """Return a relevance score for each (query, passage) pair."""
        pairs = [(query, p) for p in passages]
        scores = self.model.predict(pairs, show_progress_bar=False)
        return [float(s) for s in scores]


# ── Result container ───────────────────────────────────────────────────


@dataclass
class RerankResult:
    """Holds the full retrieve-then-rerank output plus timing info."""

    query: str
    results: list[dict[str, Any]] = field(default_factory=list)
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.retrieval_ms + self.rerank_ms


# ── Pipeline ───────────────────────────────────────────────────────────


def retrieve_and_rerank(
    query: str,
    faiss_index: faiss.Index,
    documents: list[str],
    metadatas: list[dict[str, Any]],
    embedder: Embedder,
    reranker: Reranker,
    retrieve_k: int = DEFAULT_RETRIEVE_K,
    rerank_n: int = DEFAULT_RERANK_N,
    min_rerank_score: float = 0.6,
) -> RerankResult:
    """Full retrieve → rerank pipeline with latency tracking.

    Returns a ``RerankResult`` whose ``.results`` list contains *rerank_n*
    dicts sorted by CrossEncoder score (best first).  Each dict has::

        rank, rerank_score, faiss_score, faiss_rank,
        document, metadata

    Passages whose CrossEncoder score falls below *min_rerank_score* are
    dropped.  If no passage clears the threshold, ``.results`` is empty and
    the caller should treat the query as out-of-scope.
    """
    out = RerankResult(query=query)

    # ── 1. Retrieve ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    query_vec = np.ascontiguousarray(
        np.asarray(embedder.embed_query(query), dtype=np.float32).reshape(1, -1)
    )
    dists, indices = faiss_index.search(query_vec, retrieve_k)
    out.retrieval_ms = (time.perf_counter() - t0) * 1000

    docs: list[str] = []
    metas: list[dict[str, Any]] = []
    faiss_scores: list[float] = []
    for score, idx in zip(dists[0], indices[0]):
        if idx < 0:
            continue
        docs.append(documents[idx])
        metas.append(metadatas[idx])
        faiss_scores.append(float(score))

    if not docs:
        return out

    # ── 2. Rerank ───────────────────────────────────────────────────
    t1 = time.perf_counter()
    rerank_scores = reranker.score(query, docs)
    out.rerank_ms = (time.perf_counter() - t1) * 1000

    # ── 3. Sort by score descending, apply threshold, keep top N ────
    ranked = sorted(enumerate(rerank_scores), key=lambda x: x[1], reverse=True)

    for new_rank, (orig_idx, score) in enumerate(ranked[:rerank_n], start=1):
        if score < min_rerank_score:
            break
        out.results.append({
            "rank": new_rank,
            "rerank_score": score,
            "faiss_score": faiss_scores[orig_idx],
            "faiss_rank": orig_idx + 1,
            "document": docs[orig_idx],
            "metadata": metas[orig_idx],
        })

    return out
