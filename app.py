import streamlit as st

from src.index.embed import load_index
from src.pipeline import classify_uploads, run_chunking, run_indexing, run_ingest, save_uploads
from src.rag.llm import LLM_CATALOG, ask_llm
from src.rag.rerank import Reranker, retrieve_and_rerank

EMBEDDER_MODEL = "bge-base-en-v1.5"
RERANKER_MODEL = "bge-reranker-v2-m3"


@st.cache_resource
def load_resources():
    faiss_index, documents, metadatas, embedder = load_index(EMBEDDER_MODEL)
    reranker = Reranker(RERANKER_MODEL)
    return faiss_index, documents, metadatas, embedder, reranker


def format_pages(meta: dict) -> str:
    start = meta.get("page_start", "?")
    end = meta.get("page_end", "?")
    return f"p. {start}" if start == end else f"p. {start}-{end}"


def format_match(score: float) -> str:
    return f"{score * 100:.0f}% match"


st.set_page_config(page_title="FDA Guidance RAG Bot")
st.title("FDA Guidance RAG Bot")

with st.sidebar:
    model_key = st.selectbox("Model", list(LLM_CATALOG), index=0)
    passage_count = st.slider("Number of passages", 1, 10, 5)

    st.divider()

    with st.expander("Upload Documents"):
        if "upload_key" not in st.session_state:
            st.session_state.upload_key = 0

        uploaded_files = st.file_uploader(
            "Add PDFs to the corpus",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.upload_key}",
        )

        if uploaded_files:
            classified = classify_uploads(
                [(f.name, f.read()) for f in uploaded_files]
            )

            new_count = sum(1 for c in classified if c["status"] == "new")
            updated_count = sum(1 for c in classified if c["status"] == "updated")
            dup_count = sum(1 for c in classified if c["status"] == "duplicate")

            for item in classified:
                if item["status"] == "new":
                    st.success(f"New: {item['filename']}")
                elif item["status"] == "updated":
                    st.warning(f"Updated: {item['filename']}")
                else:
                    st.info(f"Already up to date: {item['filename']}")

            actionable = new_count + updated_count
            if actionable > 0:
                if st.button(f"Process {actionable} document(s)"):
                    save_uploads(classified)

                    try:
                        with st.status("Running pipeline...", expanded=True) as status:
                            st.write("Phase A — Extracting pages from PDFs...")
                            r_a = run_ingest()
                            st.write(f"Phase A done — {r_a['pages']} pages from {r_a['pdfs']} PDFs")

                            st.write("Phase B — Building chunks...")
                            r_b = run_chunking()
                            st.write(f"Phase B done — {r_b['chunks']} chunks from {r_b['docs']} documents")

                            st.write("Phase C — Embedding and indexing (this may take a few minutes)...")
                            r_c = run_indexing()
                            st.write(f"Phase C done — {r_c['indexed']} vectors indexed")

                            status.update(label="Pipeline complete!", state="complete")

                        st.cache_resource.clear()
                        st.session_state.upload_key += 1
                        st.rerun()

                    except Exception as exc:
                        st.error(f"Pipeline failed: {exc}")

if "history" not in st.session_state:
    st.session_state.history = []

for exchange in st.session_state.history:
    with st.chat_message("user"):
        st.write(exchange["query"])
    with st.chat_message("assistant"):
        if exchange["llm_result"].error:
            st.error(exchange["llm_result"].error)
        else:
            st.write(exchange["llm_result"].answer)
        if not exchange["rerank_result"].results:
            st.warning("No passages retrieved.")
        for item in exchange["rerank_result"].results:
            meta = item["metadata"]
            title = (
                f'{meta.get("source_filename", "unknown")} | '
                f'{format_pages(meta)} | {format_match(item["rerank_score"])}'
            )
            with st.expander(title):
                st.caption(
                    f'Source: {meta.get("source_filename", "unknown")} | '
                    f'Pages: {format_pages(meta)} | '
                    f'Match: {format_match(item["rerank_score"])}'
                )
                st.write(item["document"])

query = st.chat_input("Ask a question about medical device documentation...")

if query:
    with st.chat_message("user"):
        st.write(query)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving passages and generating answer..."):
            faiss_index, documents, metadatas, embedder, reranker = load_resources()
            rerank_result = retrieve_and_rerank(
                query=query,
                faiss_index=faiss_index,
                documents=documents,
                metadatas=metadatas,
                embedder=embedder,
                reranker=reranker,
                retrieve_k=100,
                rerank_n=passage_count,
            )
            llm_result = ask_llm(query, rerank_result.results, model_key)

        if llm_result.error:
            st.error(llm_result.error)
        else:
            st.write(llm_result.answer)

        if not rerank_result.results:
            st.warning("No passages retrieved.")

        for item in rerank_result.results:
            meta = item["metadata"]
            title = (
                f'{meta.get("source_filename", "unknown")} | '
                f'{format_pages(meta)} | {format_match(item["rerank_score"])}'
            )
            with st.expander(title):
                st.caption(
                    f'Source: {meta.get("source_filename", "unknown")} | '
                    f'Pages: {format_pages(meta)} | '
                    f'Match: {format_match(item["rerank_score"])}'
                )
                st.write(item["document"])

    st.session_state.history.append({
        "query": query,
        "llm_result": llm_result,
        "rerank_result": rerank_result,
    })
