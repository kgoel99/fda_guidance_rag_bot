"""Phase C - Embed chunks and index into FAISS (persistent, versioned).

We pre-compute embeddings ourselves so that document vs. query prefixes
are applied correctly (important for BGE models). FAISS stores the
vectors and we always pass embedded queries at search time.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Model catalogue ─────────────────────────────────────────────────────

MODEL_CATALOG: dict[str, dict[str, str]] = {
    "bge-base-en-v1.5": {
        "hf_name": "BAAI/bge-base-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
    },
    "bge-large-en-v1.5": {
        "hf_name": "BAAI/bge-large-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
    },
    "bge-m3": {
        "hf_name": "BAAI/bge-m3",
        "query_prefix": "",
    },
}

FAISS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "faiss"
ADD_BATCH = 500

# ── Helpers ─────────────────────────────────────────────────────────────


def index_name(model_key: str, version: int = 1) -> str:
    """Deterministic, never-overwritten index name."""
    return f"fda_chunks__emb-{model_key}__v{version}"


def _artifact_paths(name: str, faiss_dir: Path) -> tuple[Path, Path, Path]:
    index_path = faiss_dir / f"{name}.faiss"
    meta_path = faiss_dir / f"{name}_meta.pkl"
    docs_path = faiss_dir / f"{name}_docs.pkl"
    return index_path, meta_path, docs_path


# ── Embedder ────────────────────────────────────────────────────────────


class Embedder:
    """Wraps a SentenceTransformer with the right prefix handling."""

    def __init__(self, model_key: str) -> None:
        if model_key not in MODEL_CATALOG:
            raise ValueError(
                f"Unknown model '{model_key}'. Choose from: {list(MODEL_CATALOG)}"
            )
        cfg = MODEL_CATALOG[model_key]
        self.model_key = model_key
        self.hf_name = cfg["hf_name"]
        self.query_prefix = cfg["query_prefix"]
        self.model = SentenceTransformer(self.hf_name)

    def embed_documents(
        self, texts: list[str], batch_size: int = 64,
    ) -> np.ndarray:
        """Embed document texts (no prefix for BGE v1.5, none for M3)."""
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=True,
        )

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query (applies query_prefix when needed)."""
        q = self.query_prefix + text if self.query_prefix else text
        return self.model.encode(q, normalize_embeddings=True).tolist()


# ── Index builder ───────────────────────────────────────────────────────


def build_index(
    chunks: list[dict[str, Any]],
    model_key: str,
    version: int = 1,
    faiss_dir: Path | None = None,
) -> tuple[faiss.IndexFlatIP, int]:
    """Embed *chunks* and persist a versioned FAISS index.

    Returns ``(index, items_added)``.
    """
    fdir = faiss_dir or FAISS_DIR
    fdir.mkdir(parents=True, exist_ok=True)

    name = index_name(model_key, version)
    index_path, meta_path, docs_path = _artifact_paths(name, fdir)

    if index_path.exists() and meta_path.exists() and docs_path.exists():
        existing_index = faiss.read_index(str(index_path))
        with open(meta_path, "rb") as f:
            existing_meta = pickle.load(f)
        with open(docs_path, "rb") as f:
            existing_docs = pickle.load(f)
        if (
            existing_index.ntotal == len(chunks)
            and len(existing_meta) == len(chunks)
            and len(existing_docs) == len(chunks)
        ):
            print(
                f"  Index '{name}' already has {len(chunks)} "
                f"items — skipping rebuild."
            )
            return existing_index, 0
        print(
            f"  Index '{name}' has {existing_index.ntotal} vectors, "
            f"expected {len(chunks)}. Rebuilding."
        )

    emb = Embedder(model_key)
    texts = [c["chunk_text"] for c in chunks]
    print(f"  Embedding {len(texts)} chunks with {emb.hf_name} …")
    embeddings = np.asarray(emb.embed_documents(texts), dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding matrix, got shape {embeddings.shape}"
        )

    metadatas = [
        {
            "stable_id": c["stable_id"],
            "version_id": c["version_id"],
            "source_filename": c["source_filename"],
            "title": c.get("title", ""),
            "published_date": c.get("published_date", ""),
            "page_start": c["page_start"],
            "page_end": c["page_end"],
            "section_path": c.get("section_path", ""),
            "chunk_index": c["chunk_index"],
            "anchor_text": c["anchor_text"],
            "anchor_sha256": c["anchor_sha256"],
        }
        for c in chunks
    ]

    index = faiss.IndexFlatIP(int(embeddings.shape[1]))
    for start in range(0, len(texts), ADD_BATCH):
        end = min(start + ADD_BATCH, len(texts))
        index.add(np.ascontiguousarray(embeddings[start:end]))

    faiss.write_index(index, str(index_path))
    with open(meta_path, "wb") as f:
        pickle.dump(metadatas, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(docs_path, "wb") as f:
        pickle.dump(texts, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"  Indexed {index.ntotal} chunks into '{name}'")
    return index, int(index.ntotal)


def load_index(
    model_key: str,
    version: int = 1,
    faiss_dir: Path | None = None,
) -> tuple[faiss.Index, list[str], list[dict[str, Any]], Embedder]:
    """Load a persisted FAISS index and its document/metadata sidecars."""
    fdir = faiss_dir or FAISS_DIR
    name = index_name(model_key, version)
    index_path, meta_path, docs_path = _artifact_paths(name, fdir)

    missing = [p for p in (index_path, meta_path, docs_path) if not p.exists()]
    if missing:
        missing_str = ", ".join(str(p.name) for p in missing)
        raise FileNotFoundError(
            f"Missing FAISS artifacts for '{name}': {missing_str}. "
            "Run build_index.py first."
        )

    index = faiss.read_index(str(index_path))
    with open(docs_path, "rb") as f:
        documents = pickle.load(f)
    with open(meta_path, "rb") as f:
        metadatas = pickle.load(f)

    if index.ntotal != len(documents) or len(documents) != len(metadatas):
        raise ValueError(
            f"Artifact count mismatch for '{name}': "
            f"index={index.ntotal}, docs={len(documents)}, meta={len(metadatas)}"
        )

    embedder = Embedder(model_key)
    return index, documents, metadatas, embedder


def search_index(
    query_vector: np.ndarray,
    faiss_index: faiss.Index,
    n_results: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Search a FAISS index with a single query vector."""
    query = np.asarray(query_vector, dtype=np.float32)
    if query.ndim == 1:
        query = query.reshape(1, -1)
    query = np.ascontiguousarray(query)
    return faiss_index.search(query, n_results)
