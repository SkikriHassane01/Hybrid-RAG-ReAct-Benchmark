#!/usr/bin/env bash
set -euo pipefail

export LLM_PROVIDER="${LLM_PROVIDER:-mock}"
export ENABLE_RERANKER="${ENABLE_RERANKER:-false}"
export CORPUS_DIR="${CORPUS_DIR:-data/sample_corpus}"

if [[ ! -d ".venv" ]]; then
  echo "[run.sh] Creating virtual environment (.venv)..."
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "[run.sh] Starting FastAPI server on http://localhost:8000 (provider=${LLM_PROVIDER})"
exec uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
