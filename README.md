# FDA Guidance RAG Bot

A retrieval-augmented generation (RAG) pipeline for querying FDA medical device guidance documents. The system provides cited, passage-level evidence from 120 regulatory documents, eliminating manual search across the FDA guidance library.

## Key Results

| Retrieval Strategy | Recall@5 |
|---|---|
| BM25 keyword baseline | 56% |
| FAISS semantic search | 68% |
| FAISS + CrossEncoder rerank | **84%** |

Improved document retrieval relevance from 54% to 82% (Recall@5) by optimizing chunking strategies and embedding models over a keyword search baseline.

## Architecture

```
PDF Corpus (120 docs)
        |
   [PyMuPDF extraction]
        |
   pages.jsonl (per-page text)
        |
   [Heading-aware chunking + RecursiveCharacterTextSplitter]
        |
   chunks.jsonl (6,945 passage-level chunks)
        |
   [BGE-base-en-v1.5 embeddings]
        |
   FAISS IndexFlatIP (cosine similarity)
        |
   [Query] --> Embed query --> FAISS top-100 --> CrossEncoder rerank (top-5)
        |
   [Ollama LLM] --> Grounded answer with (document, page) citations
```

### Components

- **Ingestion** (`src/ingest/`): PyMuPDF extraction with deterministic canonicalization
- **Chunking** (`src/ingest/chunker.py`): FDA heading-aware splitting with hierarchical section paths, fallback to RecursiveCharacterTextSplitter for oversized sections
- **Embedding** (`src/index/embed.py`): BGE model family with proper query prefix handling, FAISS persistence
- **Reranking** (`src/rag/rerank.py`): CrossEncoder (BGE-reranker-v2-m3) reranking of top-K FAISS candidates
- **Generation** (`src/rag/llm.py`): Grounded QA via Ollama with strict citation enforcement
- **Baseline** (`src/index/bm25_baseline.py`): BM25Okapi keyword search for comparison
- **App** (`app.py`): Streamlit interface for interactive queries

## Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/) installed and running (for LLM inference)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd fda_guidance_rag_bot

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Pull Ollama models
ollama pull qwen2.5:3b
ollama pull llama3.1:8b
```

### Data Pipeline

Download 120 FDA CDRH guidance PDFs into `data/raw_pdfs/`, then run:

```bash
# 1. Extract pages from PDFs
python scripts/ingest_pages.py

# 2. Build heading-aware chunks
python scripts/build_chunks.py

# 3. Build FAISS vector index
python scripts/build_index.py bge-base-en-v1.5
```

### Run the App

```bash
streamlit run app.py
```

### Run Evaluation

```bash
# Retrieval evaluation (Recall@5 across BM25, FAISS, FAISS+rerank)
python eval/eval_retrieval.py

# LLM bake-off (compares Ollama models on grounded QA)
python eval/eval_llms.py
```

## Project Structure

```
fda_guidance_rag_bot/
  app.py                    # Streamlit UI
  requirements.txt
  src/
    ingest/
      extract.py            # PDF page extraction (PyMuPDF)
      chunker.py            # Heading-aware chunking
    index/
      embed.py              # FAISS indexing + BGE embeddings
      bm25_baseline.py      # BM25 keyword search baseline
    rag/
      rerank.py             # CrossEncoder retrieve-then-rerank
      llm.py                # Ollama grounded QA
  scripts/
    ingest_pages.py         # Phase A: PDFs -> pages.jsonl
    build_chunks.py         # Phase B: pages -> chunks.jsonl
    build_index.py          # Phase C: chunks -> FAISS index
    test_retrieval.py       # Phase C verification
    test_rerank.py          # Phase D verification
  eval/
    eval_set.json           # 30-question evaluation set (25 in-scope + 5 out-of-scope)
    eval_retrieval.py       # Recall@5 evaluation
    eval_llms.py            # LLM comparison bake-off
  data/                     # (not tracked in git)
    raw_pdfs/               # 120 FDA guidance PDFs
    corpus/                 # pages.jsonl, chunks.jsonl
    faiss/                  # FAISS index + metadata sidecars
```

## Embedding Models

| Model | Dimensions | Notes |
|---|---|---|
| `bge-base-en-v1.5` | 768 | Default. Fast, good quality. |
| `bge-large-en-v1.5` | 1024 | Higher quality, slower. |
| `bge-m3` | 1024 | Multilingual, no query prefix. |

## Reranker Models

| Model | Notes |
|---|---|
| `ms-marco-MiniLM-L-6-v2` | Fast, lightweight |
| `bge-reranker-base` | Good accuracy |
| `bge-reranker-v2-m3` | Best accuracy (default) |
