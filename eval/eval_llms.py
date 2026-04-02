#!/usr/bin/env python3
"""Phase E -- LLM bake-off: compare local Ollama models on grounded FDA QA.

For each eval question:
1. Retrieve + rerank (identical context for all models).
2. Send the same prompt + context to each Ollama model.
3. Log: latency, citation compliance, not-found behaviour, answer text.

Usage:
    python eval/eval_llms.py
    python eval/eval_llms.py --models qwen2.5:3b
    python eval/eval_llms.py --models qwen2.5:3b llama3.1:8b --num-questions 10
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.index.embed import MODEL_CATALOG, load_index  # noqa: E402
from src.rag.rerank import RERANKER_CATALOG, Reranker, retrieve_and_rerank  # noqa: E402
from src.rag.llm import LLM_CATALOG, ask_llm  # noqa: E402

EVAL_SET_PATH = ROOT / "eval" / "eval_set.json"
RESULTS_DIR = ROOT / "eval" / "results"
RERANK_N = 5
RETRIEVE_K = 50

_CITATION_RE = re.compile(r"\([^)]*\.pdf[^)]*p\.\s*\d+[^)]*\)", re.IGNORECASE)

_NOT_FOUND_PHRASES = [
    "not found in provided documents",
    "not found in the provided documents",
    "not found in the retrieved passages",
    "cannot be answered",
    "no relevant information",
    "do not contain",
    "does not contain",
    "not mentioned in",
    "not addressed in",
    "no information",
    "insufficient information",
]


def count_citations(answer):
    return len(_CITATION_RE.findall(answer))


def has_not_found(answer):
    lower = answer.lower()
    return any(phrase in lower for phrase in _NOT_FOUND_PHRASES)


def count_paragraphs(answer):
    return sum(1 for p in answer.strip().split("\n\n") if p.strip())


def citation_compliance(answer):
    """Fraction of paragraphs containing at least one citation.
    Returns 1.0 for not-found answers (correct behaviour).
    """
    if has_not_found(answer):
        return 1.0
    paragraphs = [p.strip() for p in answer.strip().split("\n\n") if p.strip()]
    if not paragraphs:
        return 0.0
    cited = sum(1 for p in paragraphs if _CITATION_RE.search(p))
    return cited / len(paragraphs)


def main():
    parser = argparse.ArgumentParser(description="LLM bake-off on FDA guidance eval set")
    parser.add_argument("--models", nargs="+", default=list(LLM_CATALOG), help="Ollama model keys")
    parser.add_argument("--embedder", default="bge-base-en-v1.5", help="Bi-encoder key")
    parser.add_argument("--reranker", default="ms-marco-MiniLM-L-6-v2", help="Reranker key")
    parser.add_argument("--num-questions", type=int, default=None, help="Limit to first N questions")
    parser.add_argument("--rerank-n", type=int, default=RERANK_N, help="Top N passages after reranking")
    args = parser.parse_args()

    for mk in args.models:
        if mk not in LLM_CATALOG:
            parser.error("Unknown LLM '{}'. Choose from: {}".format(mk, list(LLM_CATALOG)))

    with open(EVAL_SET_PATH) as f:
        eval_data = json.load(f)
    questions = eval_data["questions"]
    if args.num_questions:
        questions = questions[:args.num_questions]
    print("Eval set     : {} questions".format(len(questions)))

    try:
        faiss_index, documents, metadatas, embedder = load_index(args.embedder)
    except FileNotFoundError as exc:
        print("ERROR: {}".format(exc))
        sys.exit(1)

    print("Index        : {} chunks".format(faiss_index.ntotal))
    print("Loading bi-encoder   : {}".format(args.embedder))
    print("Loading cross-encoder: {}".format(args.reranker))
    reranker = Reranker(args.reranker)
    print("LLM models   : {}\n".format(", ".join(args.models)))

    all_results = []

    for qi, q in enumerate(questions, start=1):
        qid = q["id"]
        query = q["query"]
        expect_found = q.get("expect_found", True)

        print("\n" + "=" * 80)
        print("  [{}] Q{}/{}: {}".format(qid, qi, len(questions), query))
        print("  expect_found={}".format(expect_found))
        print("=" * 80)

        rr = retrieve_and_rerank(
            query,
            faiss_index,
            documents,
            metadatas,
            embedder,
            reranker,
            retrieve_k=RETRIEVE_K,
            rerank_n=args.rerank_n,
        )
        passages = rr.results
        print("  retrieval: {:.0f}ms  rerank: {:.0f}ms".format(rr.retrieval_ms, rr.rerank_ms))

        if not passages:
            print("  WARNING: no passages retrieved -- skipping LLM calls")
            continue

        tm = passages[0]["metadata"]
        print("  top passage: {} p.{}-{}  score={:.4f}".format(
            tm["source_filename"], tm["page_start"], tm["page_end"],
            passages[0]["rerank_score"]))

        for model_key in args.models:
            label = LLM_CATALOG[model_key]["label"]
            print("\n  --- {} ({}) ---".format(model_key, label))

            llm_result = ask_llm(query=query, passages=passages, model_key=model_key)

            if llm_result.error:
                print("  ERROR: {}".format(llm_result.error))
                all_results.append({"qid": qid, "query": query, "model": model_key,
                                    "error": llm_result.error})
                continue

            cites = count_citations(llm_result.answer)
            nf = has_not_found(llm_result.answer)
            compliance = citation_compliance(llm_result.answer)
            paras = count_paragraphs(llm_result.answer)
            nf_correct = (nf == (not expect_found))

            print("  latency       : {:.0f}ms".format(llm_result.latency_ms))
            print("  citations     : {}".format(cites))
            print("  paragraphs    : {}".format(paras))
            print("  cite_compliance: {:.0%}".format(compliance))
            print("  not_found     : {}  (expected: {})  {}".format(
                nf, not expect_found, "OK" if nf_correct else "MISMATCH"))

            snippet = llm_result.answer[:400].replace("\n", " ")
            print("  answer preview: {}".format(
                textwrap.shorten(snippet, width=100, placeholder=" ...")))

            all_results.append({
                "qid": qid, "query": query, "expect_found": expect_found,
                "model": model_key, "label": label,
                "latency_ms": round(llm_result.latency_ms, 1),
                "citations": cites, "paragraphs": paras,
                "citation_compliance": round(compliance, 3),
                "not_found": nf, "not_found_correct": nf_correct,
                "answer": llm_result.answer,
                "retrieval_ms": round(rr.retrieval_ms, 1),
                "rerank_ms": round(rr.rerank_ms, 1),
            })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / "bakeoff_{}.json".format(ts)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nRaw results saved to: {}".format(out_path))

    _print_summary(args.models, all_results, out_path)


def _print_summary(models, all_results, out_path):
    print("\n" + "=" * 80)
    print("  BAKE-OFF SUMMARY")
    print("=" * 80 + "\n")

    for model_key in models:
        rows = [r for r in all_results if r.get("model") == model_key and "error" not in r]
        if not rows:
            print("  {}: no valid results\n".format(model_key))
            continue

        label = LLM_CATALOG[model_key]["label"]
        lats = [r["latency_ms"] for r in rows]
        comps = [r["citation_compliance"] for r in rows]
        nf_ok = sum(1 for r in rows if r["not_found_correct"])
        tot_cites = sum(r["citations"] for r in rows)

        print("  {} ({})".format(model_key, label))
        print("  " + "~" * 50)
        print("    questions answered   : {}".format(len(rows)))
        print("    median latency       : {:.0f}ms".format(statistics.median(lats)))
        print("    mean latency         : {:.0f}ms".format(statistics.mean(lats)))
        print("    min / max latency    : {:.0f}ms / {:.0f}ms".format(min(lats), max(lats)))
        print("    total citations      : {}".format(tot_cites))
        print("    citation compliance  : {:.0%}".format(statistics.mean(comps)))
        print("    not-found accuracy   : {}/{} ({:.0%})".format(
            nf_ok, len(rows), nf_ok / len(rows)))
        print()

    print("=" * 80)
    print("  Full results: {}".format(out_path))
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
