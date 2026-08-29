"""FastAPI async serving layer for Hybrid RAG + ReAct Benchmark."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.agent.react_agent import (
    DeterministicMockProvider,
    OllamaMistralClient,
    ReActAgent,
    VLLMOpenAIClient,
)
from src.evaluation.ragas_eval import (
    DEFAULT_EVAL_SET,
    evaluate_pipeline,
)
from src.retrieval.chunker import Document, RecursiveChunker, load_markdown_corpus
from src.retrieval.hybrid import CrossEncoderReranker, HybridRetriever


CORPUS_DIR = Path(os.getenv("CORPUS_DIR", "data/sample_corpus"))
FRONTEND_FILE = Path("frontend/index.html")


class IngestRequest(BaseModel):
    documents: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="List of objects containing 'text', 'source', and optional 'metadata'.",
    )
    chunk_size: int = Field(default=512, ge=64, le=4096)
    chunk_overlap: int = Field(default=64, ge=0, le=1024)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=20)
    mode: str = Field(default="react", pattern="^(naive|hybrid|react)$")


class EvaluateRequest(BaseModel):
    top_k: int = Field(default=3, ge=1, le=10)


def _build_provider():
    provider_name = os.getenv("LLM_PROVIDER", "mock").lower()
    if provider_name == "ollama":
        return OllamaMistralClient(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=os.getenv("OLLAMA_MODEL", "mistral:7b-instruct"),
        )
    if provider_name == "vllm":
        return VLLMOpenAIClient(
            base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8001/v1"),
            model=os.getenv("VLLM_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"),
        )
    return DeterministicMockProvider()


def _build_reranker():
    if os.getenv("ENABLE_RERANKER", "false").lower() == "true":
        return CrossEncoderReranker(
            model_name=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
        )
    return None


retriever = HybridRetriever(reranker=_build_reranker())
chunker = RecursiveChunker(chunk_size=512, chunk_overlap=64)
provider = _build_provider()
agent = ReActAgent(retriever=retriever, provider=provider, max_steps=4)

if CORPUS_DIR.exists():
    initial_docs = load_markdown_corpus(CORPUS_DIR)
    retriever.index(chunker.chunk_documents(initial_docs))


app = FastAPI(
    title="Hybrid RAG ReAct Benchmark API",
    version="0.1.0",
    description=(
        "Production-ready agentic RAG API combining BM25 + dense vector retrieval "
        "via RRF, optional cross-encoder reranking, and sandboxed ReAct tool-calling."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
async def serve_ui():
    if FRONTEND_FILE.exists():
        return FileResponse(FRONTEND_FILE)
    return {"message": "Hybrid RAG ReAct Benchmark API running. Visit /docs for OpenAPI."}


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "indexed_chunks": retriever.size,
        "provider": os.getenv("LLM_PROVIDER", "mock"),
        "reranker_enabled": retriever.reranker is not None,
    }


@app.post("/ingest")
async def ingest(payload: IngestRequest) -> Dict[str, Any]:
    if not payload.documents:
        raise HTTPException(status_code=400, detail="documents list must not be empty.")

    local_chunker = RecursiveChunker(
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    docs: List[Document] = []
    for idx, item in enumerate(payload.documents):
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        source = str(item.get("source", f"inline_doc_{idx}.md"))
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        docs.append(Document(text=text, source=source, metadata=meta))

    if not docs:
        raise HTTPException(status_code=400, detail="No non-empty documents provided.")

    new_chunks = local_chunker.chunk_documents(docs)
    retriever.add_chunks(new_chunks)
    return {
        "status": "ingested",
        "documents_added": len(docs),
        "chunks_added": len(new_chunks),
        "total_indexed_chunks": retriever.size,
    }


@app.post("/query")
async def query(payload: QueryRequest) -> Dict[str, Any]:
    if retriever.size == 0:
        raise HTTPException(status_code=400, detail="Index is empty. Call /ingest first.")

    if payload.mode == "naive":
        hits = retriever.search_dense(payload.question, top_k=payload.top_k)
        answer = " ".join(h.chunk.text[:220] for h in hits[:2]) or "No relevant chunks found."
        return {
            "mode": "naive",
            "question": payload.question,
            "answer": answer,
            "citations": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "source": h.chunk.source,
                    "score": h.score,
                    "retriever": h.retriever,
                    "excerpt": h.chunk.text[:220],
                }
                for h in hits
            ],
            "steps": [],
        }

    if payload.mode == "hybrid":
        hits = retriever.search(payload.question, top_k=payload.top_k)
        answer = " ".join(h.chunk.text[:220] for h in hits[:2]) or "No relevant chunks found."
        return {
            "mode": "hybrid",
            "question": payload.question,
            "answer": answer,
            "citations": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "source": h.chunk.source,
                    "score": h.score,
                    "retriever": h.retriever,
                    "excerpt": h.chunk.text[:220],
                }
                for h in hits
            ],
            "steps": [],
        }

    result = agent.run(payload.question, top_k=payload.top_k)
    return {
        "mode": "react",
        "question": result.question,
        "answer": result.answer,
        "latency_ms": result.latency_ms,
        "citations": result.citations,
        "steps": [
            {
                "step": s.step,
                "thought": s.thought,
                "action": s.action,
                "action_input": s.action_input,
                "observation": s.observation,
            }
            for s in result.steps
        ],
    }


@app.post("/query/stream")
async def query_stream(payload: QueryRequest) -> StreamingResponse:
    """Stream ReAct reasoning steps and final grounded answer as SSE events."""
    if retriever.size == 0:
        raise HTTPException(status_code=400, detail="Index is empty. Call /ingest first.")

    async def event_generator() -> AsyncIterator[str]:
        result = agent.run(payload.question, top_k=payload.top_k)
        for step in result.steps:
            event_payload = {
                "type": "step",
                "step": step.step,
                "thought": step.thought,
                "action": step.action,
                "action_input": step.action_input,
            }
            yield f"data: {json.dumps(event_payload)}\n\n"

        final_payload = {
            "type": "final",
            "answer": result.answer,
            "citations": result.citations,
            "latency_ms": result.latency_ms,
        }
        yield f"data: {json.dumps(final_payload)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/evaluate")
async def evaluate(payload: EvaluateRequest) -> Dict[str, Any]:
    if retriever.size == 0:
        raise HTTPException(status_code=400, detail="Index is empty. Call /ingest first.")

    def _naive_runner(question: str):
        hits = retriever.search_dense(question, top_k=payload.top_k)
        answer = " ".join(h.chunk.text[:240] for h in hits[:2])
        return answer, [h.chunk.text for h in hits]

    def _hybrid_runner(question: str):
        hits = retriever.search(question, top_k=payload.top_k)
        answer = " ".join(h.chunk.text[:240] for h in hits[:2])
        return answer, [h.chunk.text for h in hits]

    def _react_runner(question: str):
        res = agent.run(question, top_k=payload.top_k)
        return res.answer, [h.chunk.text for h in res.retrieved_chunks]

    return {
        "naive_rag": evaluate_pipeline(DEFAULT_EVAL_SET, _naive_runner).to_dict(),
        "hybrid_rrf": evaluate_pipeline(DEFAULT_EVAL_SET, _hybrid_runner).to_dict(),
        "react_agent": evaluate_pipeline(DEFAULT_EVAL_SET, _react_runner).to_dict(),
    }
