# Hybrid-RAG-ReAct-Benchmark

Production-ready agentic RAG engine combining **hybrid BM25 + dense vector retrieval**, **Reciprocal Rank Fusion (RRF)**, optional **cross-encoder reranking (`BAAI/bge-reranker-base`)**, **local Mistral-7B ReAct tool-calling**, and an automated **RAGAS-style evaluation harness**.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Streaming%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Architecture

```mermaid
flowchart LR
    U[User Query / Citation UI] --> API[FastAPI Async API\n/query & /query/stream SSE]
    API --> AG[ReAct Agent Orchestrator\nOllama Mistral-7B / vLLM / Mock]
    AG --> T1[search_docs Tool]
    AG --> T2[AST Calculator Tool\nNo eval/exec]
    AG --> T3[Read-Only SQL Tool\nSELECT/WITH only]

    T1 --> HY[Hybrid Retriever\nRRF k=60]
    HY --> BM[BM25Okapi\nLexical Index]
    HY --> DV[Dense Vectors\nEmbedder / ChromaDB]
    HY --> RR[Cross-Encoder Reranker\nBAAI/bge-reranker-base]
    RR --> AG

    AG --> EV[RAGAS-Style Eval Harness\nFaithfulness / Recall / F1 / P95]
```

## Key Features

- **Markdown-Aware Recursive Chunker** (`src/retrieval/chunker.py`) — preserves section heading provenance, deterministic chunk IDs, and configurable overlap.
- **Exact BM25Okapi Retriever** (`src/retrieval/bm25.py`) — pure-Python/NumPy lexical engine with zero heavy download dependencies for CI and offline runs.
- **Hybrid RRF + Reranker Interface** (`src/retrieval/hybrid.py`) — merges BM25 and dense cosine candidates via Reciprocal Rank Fusion (`k=60`) with pluggable `SentenceTransformerEmbedder` and `CrossEncoderReranker` (`BAAI/bge-reranker-base`).
- **Sandboxed ReAct Tools** (`src/agent/tools.py`) — AST-allowlisted arithmetic evaluator (no `eval`/`exec`) and read-only SQLite query validator blocking DDL/DML/PRAGMA/stacked queries.
- **Local LLM Orchestrator** (`src/agent/react_agent.py`) — supports local Ollama (`mistral:7b-instruct`), OpenAI-compatible vLLM, and a deterministic mock provider for reproducible tests.
- **FastAPI Streaming API & Dark Citation UI** (`src/api/main.py`, `frontend/index.html`) — `/health`, `/ingest`, `/query`, `/query/stream` (SSE), and `/evaluate`.

---

## Ablation Benchmark

No fabricated numbers are committed to this repository. Run the benchmark on your local hardware (with `mock`, `ollama`, or `--rerank`) to populate real metrics:

```bash
python scripts/benchmark.py --provider ollama --model mistral:7b-instruct --rerank --output benchmark_results.json
```

| Pipeline | Faithfulness | Context Recall | Answer Correctness | P50 Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Dense RAG** | Pending real run — run `python scripts/benchmark.py` | Pending real run — run `python scripts/benchmark.py` | Pending real run — run `python scripts/benchmark.py` | Pending real run | Pending real run |
| **Hybrid BM25 + RRF (+ Rerank)** | Pending real run — run `python scripts/benchmark.py` | Pending real run — run `python scripts/benchmark.py` | Pending real run — run `python scripts/benchmark.py` | Pending real run | Pending real run |
| **ReAct Agent (Mistral-7B)** | Pending real run — run `python scripts/benchmark.py` | Pending real run — run `python scripts/benchmark.py` | Pending real run — run `python scripts/benchmark.py` | Pending real run | Pending real run |

---

## Quick Start

### 1. Local (One Command)
```bash
./scripts/run.sh
```
Open `http://localhost:8000` for the dark citation UI or `http://localhost:8000/docs` for Swagger OpenAPI docs.

### 2. Docker Compose (API + Ollama)
```bash
docker compose up --build
```
Pull Mistral-7B inside the Ollama container:
```bash
docker exec -it hybrid-rag-ollama ollama pull mistral:7b-instruct
```

### 3. Run Tests & Offline Benchmark
```bash
python3 -m unittest discover -s tests -v
python3 scripts/benchmark.py --provider mock
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, indexed chunk count, active provider, reranker flag |
| `POST` | `/ingest` | Chunk and index new documents into BM25 + dense memory |
| `POST` | `/query` | Run `naive`, `hybrid`, or `react` retrieval/generation |
| `POST` | `/query/stream` | Stream ReAct thoughts, tool calls, final answer, and citations over SSE |
| `POST` | `/evaluate` | Run the evaluation harness across all 3 pipelines |

---

## Project Structure

```text
Hybrid-RAG-ReAct-Benchmark/
├── data/sample_corpus/          # Public-domain AI/ML markdown docs
├── frontend/index.html          # Minimal dark citation UI
├── scripts/
│   ├── benchmark.py             # Ablation benchmark runner
│   └── run.sh                   # One-command local launcher
├── src/
│   ├── agent/                   # Sandboxed tools & ReAct orchestrator
│   ├── api/main.py              # FastAPI async + SSE streaming server
│   ├── evaluation/ragas_eval.py # Faithfulness, Recall, F1, P95 metrics
│   └── retrieval/               # Recursive chunker, BM25Okapi, Hybrid RRF
├── tests/                       # Unit tests (unittest / pytest compatible)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Author

- **Hassane Skikri** — GitHub: [@SkikriHassane01](https://github.com/SkikriHassane01) · LinkedIn: [hassane-skikri](https://www.linkedin.com/in/hassane-skikri)

## License

MIT License — see [LICENSE](LICENSE).
