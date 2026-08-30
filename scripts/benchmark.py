#!/usr/bin/env python3
"""Run ablation benchmark across Naive RAG, Hybrid RRF, and ReAct Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.react_agent import DeterministicMockProvider, OllamaMistralClient, ReActAgent
from src.evaluation.ragas_eval import DEFAULT_EVAL_SET, evaluate_pipeline
from src.retrieval.chunker import RecursiveChunker, load_markdown_corpus
from src.retrieval.hybrid import CrossEncoderReranker, HybridRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid RAG + ReAct ablation benchmark")
    parser.add_argument("--corpus", default="data/sample_corpus", help="Path to markdown corpus")
    parser.add_argument("--top-k", type=int, default=3, help="Chunks retrieved per query")
    parser.add_argument(
        "--provider",
        choices=["mock", "ollama"],
        default="mock",
        help="LLM backend for ReAct agent",
    )
    parser.add_argument("--model", default="mistral:7b-instruct", help="Ollama model name")
    parser.add_argument("--rerank", action="store_true", help="Enable cross-encoder reranking")
    parser.add_argument("--output", default="", help="Optional JSON output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    docs = load_markdown_corpus(ROOT / args.corpus)
    chunker = RecursiveChunker(chunk_size=512, chunk_overlap=64)
    chunks = chunker.chunk_documents(docs)

    reranker = CrossEncoderReranker() if args.rerank else None
    retriever = HybridRetriever(reranker=reranker)
    retriever.index(chunks)

    provider = (
        OllamaMistralClient(model=args.model)
        if args.provider == "ollama"
        else DeterministicMockProvider()
    )
    agent = ReActAgent(retriever=retriever, provider=provider, max_steps=4)

    def naive_runner(question: str):
        hits = retriever.search_dense(question, top_k=args.top_k)
        answer = " ".join(h.chunk.text[:240] for h in hits[:2])
        return answer, [h.chunk.text for h in hits]

    def hybrid_runner(question: str):
        hits = retriever.search(question, top_k=args.top_k, use_reranker=args.rerank)
        answer = " ".join(h.chunk.text[:240] for h in hits[:2])
        return answer, [h.chunk.text for h in hits]

    def react_runner(question: str):
        res = agent.run(question, top_k=args.top_k)
        return res.answer, [h.chunk.text for h in res.retrieved_chunks]

    results = {
        "config": {
            "corpus": args.corpus,
            "documents": len(docs),
            "chunks": len(chunks),
            "top_k": args.top_k,
            "provider": args.provider,
            "reranker_enabled": args.rerank,
        },
        "metrics": {
            "Naive Dense RAG": evaluate_pipeline(DEFAULT_EVAL_SET, naive_runner).to_dict(),
            "Hybrid BM25 + RRF": evaluate_pipeline(DEFAULT_EVAL_SET, hybrid_runner).to_dict(),
            "ReAct Agent": evaluate_pipeline(DEFAULT_EVAL_SET, react_runner).to_dict(),
        },
    }

    print("| Pipeline | Faithfulness | Context Recall | Answer Correctness | P50 (ms) | P95 (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, m in results["metrics"].items():
        print(
            f"| {name} | {m['faithfulness']:.4f} | {m['context_recall']:.4f} | "
            f"{m['answer_correctness']:.4f} | {m['p50_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |"
        )

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
