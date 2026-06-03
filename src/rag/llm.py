"""Phase E – Grounded QA via Ollama-hosted local LLMs.

Provides a strict system prompt that forces the model to:
1. Answer ONLY from retrieved passages.
2. Cite every claim with (doc, page).
3. Say "Not found in provided documents" when context is insufficient.
4. Never invent FDA requirements.

Uses ``langchain-ollama`` so all model inference happens in Ollama's
runtime — zero dependency collisions with the Python ML stack.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage


# ── LLM catalogue ────────────────────────────────────────────────────

LLM_CATALOG: dict[str, dict[str, Any]] = {
    "qwen2.5:3b": {
        "ollama_name": "qwen2.5:3b",
        "label": "fast-small",
        "description": "Qwen 2.5 3B — fast, good instruction following",
    },
    "llama3.1:8b": {
        "ollama_name": "llama3.1:8b",
        "label": "quality-mid",
        "description": "Llama 3.1 8B — strong reasoning, slower on CPU",
    },
}

# ── System prompt ─────────────────────────────────────────────────────

GROUNDED_QA_SYSTEM_PROMPT = """\
You are an FDA regulatory guidance assistant. You answer questions \
about FDA guidance documents ONLY using the retrieved passages provided \
below. Follow these rules strictly:

1. BASE EVERY STATEMENT on the retrieved passages. Do not use outside \
knowledge or assume information not present in the context.
2. CITE EVERY CLAIM by referencing the source document filename and \
page number(s) in parentheses, e.g. (Guidance-Foo.pdf, p. 12-13).
3. If multiple passages support a point, cite all of them.
4. If the retrieved passages do NOT contain enough information to \
answer the question, respond exactly: \
"Not found in provided documents."
5. NEVER invent, fabricate, or extrapolate FDA requirements, \
definitions, or recommendations beyond what the passages state.
6. Keep answers concise, factual, and well-structured. Use bullet \
points or numbered lists when the answer involves multiple items.
"""


def _build_context_block(passages: list[dict[str, Any]]) -> str:
    """Format retrieved passages into a numbered context block."""
    parts: list[str] = []
    for i, p in enumerate(passages, start=1):
        meta = p.get("metadata", p)
        filename = meta.get("source_filename", "unknown")
        ps = meta.get("page_start", "?")
        pe = meta.get("page_end", "?")
        text = p.get("document", p.get("chunk_text", ""))
        parts.append(
            f"[Passage {i}] ({filename}, p. {ps}-{pe})\n{text}"
        )
    return "\n\n---\n\n".join(parts)


def _build_user_message(query: str, passages: list[dict[str, Any]]) -> str:
    """Compose the user message with context + question."""
    context = _build_context_block(passages)
    return (
        f"### Retrieved passages\n\n{context}\n\n"
        f"---\n\n### Question\n\n{query}"
    )


# ── Result container ──────────────────────────────────────────────────

@dataclass
class LLMResult:
    """Holds a single LLM answer plus diagnostics."""

    query: str
    model_key: str
    answer: str = ""
    latency_ms: float = 0.0
    passages_used: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""


# ── Core answering function ───────────────────────────────────────────

def ask_llm(
    query: str,
    passages: list[dict[str, Any]],
    model_key: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> LLMResult:
    """Send a grounded QA request to an Ollama model.

    Parameters
    ----------
    query : str
        The user question.
    passages : list[dict]
        Reranked passages (each with ``document`` and ``metadata``).
    model_key : str
        Key into ``LLM_CATALOG``.
    temperature : float
        Sampling temperature (0 = greedy / deterministic).
    max_tokens : int
        Max tokens in the generated answer.

    Returns
    -------
    LLMResult
        Populated with the answer text, latency, and any errors.
    """
    result = LLMResult(
        query=query,
        model_key=model_key,
        passages_used=passages,
    )

    if not passages:
        result.answer = "Not found in provided documents."
        return result

    if model_key not in LLM_CATALOG:
        result.error = (
            f"Unknown model '{model_key}'. "
            f"Choose from: {list(LLM_CATALOG)}"
        )
        return result

    cfg = LLM_CATALOG[model_key]
    ollama_name = cfg["ollama_name"]

    try:
        llm = ChatOllama(
            model=ollama_name,
            temperature=temperature,
            num_predict=max_tokens,
        )
        messages = [
            SystemMessage(content=GROUNDED_QA_SYSTEM_PROMPT),
            HumanMessage(content=_build_user_message(query, passages)),
        ]

        t0 = time.perf_counter()
        response = llm.invoke(messages)
        result.latency_ms = (time.perf_counter() - t0) * 1000
        result.answer = response.content

    except Exception as exc:
        result.error = str(exc)

    return result
