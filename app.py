import streamlit as st

from src.index.embed import load_index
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


st.set_page_config(page_title="FDA Guidance RAG Bot")
st.title("FDA Guidance RAG Bot")

with st.sidebar:
    model_key = st.selectbox("Model", list(LLM_CATALOG), index=0)
    passage_count = st.slider("Number of passages", 1, 10, 5)

with st.form("rag_form"):
    query = st.text_input("Query")
    submitted = st.form_submit_button("Submit")

if submitted:
    if not query.strip():
        st.warning("Enter a query.")
    else:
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
            st.info(llm_result.answer)

        if not rerank_result.results:
            st.warning("No passages retrieved.")

        for item in rerank_result.results:
            meta = item["metadata"]
            title = (
                f'{meta.get("source_filename", "unknown")} | '
                f'{format_pages(meta)} | score {item["rerank_score"]:.3f}'
            )
            with st.expander(title):
                st.caption(
                    f'Source: {meta.get("source_filename", "unknown")} | '
                    f'Pages: {format_pages(meta)} | '
                    f'Rerank score: {item["rerank_score"]:.3f}'
                )
                st.write(item["document"])
