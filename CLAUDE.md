# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Activate the virtual environment first
source .venv/bin/activate

# Run the Streamlit app
streamlit run app.py

# Data pipeline (run in order after placing PDFs in data/raw_pdfs/)
python scripts/ingest_pages.py          # Phase A: PDFs → data/corpus/pages.jsonl
python scripts/build_chunks.py          # Phase B: pages → data/corpus/chunks.jsonl
python scripts/build_index.py bge-base-en-v1.5  # Phase C: chunks → data/faiss/

# Evaluation
python eval/eval_retrieval.py           # Recall@5 across BM25, FAISS, FAISS+rerank
python eval/eval_llms.py                # LLM comparison bake-off
python eval/eval_retrieval.py --embedder bge-large-en-v1.5 --reranker bge-reranker-base

# Retrieval verification scripts
python scripts/test_retrieval.py
python scripts/test_rerank.py
```

## Architecture

The pipeline has five sequential phases:

**A → B → C → D → E**

- **A (Ingest)** — `src/ingest/extract.py` uses PyMuPDF to extract one JSONL record per page into `data/corpus/pages.jsonl`. Each record carries `stable_id`, `version_id`, `source_filename`, `page_num`, and `page_text`.

- **B (Chunk)** — `src/ingest/chunker.py` consumes `pages.jsonl` and produces `data/corpus/chunks.jsonl` (~6,945 records). Chunking is heading-aware: it detects FDA-style headings (Roman numerals, all-caps titles, dotted numbers) to build hierarchical `section_path` strings (e.g. `"II. SCOPE > A. Definitions"`), then uses LangChain's `RecursiveCharacterTextSplitter` as a fallback for oversized sections. Tunable constants: `CHUNK_TARGET=1500`, `CHUNK_MAX=3000`, `CHUNK_MIN=100`.

- **C (Index)** — `src/index/embed.py` embeds all chunks with a BGE model (default `bge-base-en-v1.5`) and writes three co-located artifacts to `data/faiss/`: `*.faiss` (IndexFlatIP, cosine similarity via normalized vectors), `*_docs.pkl`, and `*_meta.pkl`. Index filenames are versioned: `fda_chunks__emb-<model>__v<n>`. Build skips if artifacts already have the correct item count.

- **D (Rerank)** — `src/rag/rerank.py` implements retrieve-then-rerank: FAISS top-K (default 100) → CrossEncoder scoring → top-N. Returns a `RerankResult` dataclass with per-passage `rerank_score`, `faiss_score`, and `metadata`.

- **E (Generate)** — `src/rag/llm.py` sends reranked passages to a local Ollama model via `langchain-ollama`. The system prompt enforces strict grounding: every claim must cite `(filename, page)`, and the model must respond "Not found in provided documents" when context is insufficient.

**App** (`app.py`) — Streamlit UI that wires D + E together, with a sidebar model/passage-count selector. Resources are cached with `@st.cache_resource`. The sidebar also exposes an upload panel: new/updated PDFs are classified by SHA-256 hash, saved, and re-indexed by calling `src/pipeline.py` functions directly (phases A–C), then `st.cache_resource.clear()` forces a hot-reload of the FAISS index.

**`src/pipeline.py`** — Programmatic orchestration wrapper around phases A–C. Used by `app.py` for in-process pipeline runs (no subprocess needed). Exposes `classify_uploads`, `save_uploads`, `run_ingest`, `run_chunking`, and `run_indexing`. Also removes stale FAISS artifacts before rebuild so indexing always runs fresh rather than skipping.

**BM25 baseline** (`src/index/bm25_baseline.py`) — `BM25Okapi` wrapper over `chunk_text` for keyword search. Used by `eval/eval_retrieval.py` as a retrieval comparison baseline; not wired into the app UI.

## Key data shapes

- **Chunk record** (in `chunks.jsonl` and FAISS sidecars): `stable_id`, `version_id`, `source_filename`, `page_start`, `page_end`, `section_path`, `chunk_index`, `chunk_text`, `anchor_text`, `anchor_sha256`.
- **Rerank result item**: `rank`, `rerank_score`, `faiss_score`, `faiss_rank`, `document`, `metadata`.
- **`data/`** is not tracked in git; `data/raw_pdfs/` holds the 120 source PDFs.

## Model catalogs

Embedding models (`src/index/embed.py::MODEL_CATALOG`): `bge-base-en-v1.5` (default, 768d), `bge-large-en-v1.5` (1024d), `bge-m3` (1024d, no query prefix).

Reranker models (`src/rag/rerank.py::RERANKER_CATALOG`): `ms-marco-MiniLM-L-6-v2`, `bge-reranker-base`, `bge-reranker-v2-m3` (default).

LLM models (`src/rag/llm.py::LLM_CATALOG`): `qwen2.5:3b`, `llama3.1:8b` — both served locally via Ollama.

## Evaluation

`eval/eval_set.json` contains 30 questions (25 in-scope, 5 out-of-scope). `eval/eval_retrieval.py` saves timestamped JSON results to `eval/results/`. The `--embedder` and `--reranker` flags let you swap components without code changes.
