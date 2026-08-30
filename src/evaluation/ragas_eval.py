"""RAGAS-inspired evaluation harness for retrieval & grounded generation pipelines.

Computes deterministic, reference-based metrics without requiring paid API calls:
- Faithfulness: fraction of answer content tokens supported by retrieved contexts.
- Context Recall: fraction of ground-truth content tokens present in retrieved contexts.
- Answer Correctness: harmonic F1 overlap between answer and ground-truth content tokens.
- P95 Latency (ms): 95th-percentile end-to-end query latency.

When the optional `ragas` package and a local/remote LLM judge are configured,
you can swap in LLM-as-a-judge scoring on top of the same EvalSample schema.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from src.retrieval.bm25 import tokenize


@dataclass(frozen=True)
class EvalSample:
    """A single benchmark question with its reference answer and expected key facts."""

    question: str
    ground_truth: str


@dataclass(frozen=True)
class PipelineMetrics:
    """Aggregate metrics over an evaluation dataset."""

    sample_count: int
    faithfulness: float
    context_recall: float
    answer_correctness: float
    p50_latency_ms: float
    p95_latency_ms: float

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "sample_count": self.sample_count,
            "faithfulness": self.faithfulness,
            "context_recall": self.context_recall,
            "answer_correctness": self.answer_correctness,
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
        }


DEFAULT_EVAL_SET: List[EvalSample] = [
    EvalSample(
        question="How does Reciprocal Rank Fusion combine BM25 and dense retrieval scores?",
        ground_truth=(
            "Reciprocal Rank Fusion combines multiple ranked lists using 1 / (k + rank) "
            "with smoothing constant k=60 without requiring score calibration."
        ),
    ),
    EvalSample(
        question="What are the two key parameters of BM25Okapi and what do they control?",
        ground_truth=(
            "BM25Okapi uses k1 for term-frequency saturation (typically 1.2 to 2.0) "
            "and b for document-length normalization (typically 0.75)."
        ),
    ),
    EvalSample(
        question="How should production ReAct agent tools enforce safety guardrails?",
        ground_truth=(
            "Calculator tools should parse expressions via Python ast with allowlisted "
            "operators instead of eval or exec, and SQL tools should enforce read-only SELECT or WITH queries."
        ),
    ),
    EvalSample(
        question="What attention optimizations help Mistral-7B reduce KV-cache memory overhead?",
        ground_truth=(
            "Mistral-7B-Instruct uses Grouped-Query Attention (GQA) and Sliding Window Attention (SWA) "
            "to reduce KV-cache memory overhead during inference."
        ),
    ),
    EvalSample(
        question="What is the role of a cross-encoder reranker in a RAG pipeline?",
        ground_truth=(
            "A cross-encoder reranker such as BAAI/bge-reranker-base jointly attends to the query "
            "and each candidate chunk to re-score the top-K candidates with high precision."
        ),
    ),
]


def _token_set(text: str) -> set[str]:
    return set(tokenize(text, remove_stopwords=True))


def compute_faithfulness(answer: str, contexts: Sequence[str]) -> float:
    """Fraction of unique answer content tokens grounded in the retrieved contexts."""
    ans_tokens = _token_set(answer)
    if not ans_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for ctx in contexts:
        ctx_tokens.update(_token_set(ctx))
    if not ctx_tokens:
        return 0.0
    return round(len(ans_tokens & ctx_tokens) / len(ans_tokens), 4)


def compute_context_recall(ground_truth: str, contexts: Sequence[str]) -> float:
    """Fraction of unique ground-truth content tokens covered by retrieved contexts."""
    gt_tokens = _token_set(ground_truth)
    if not gt_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for ctx in contexts:
        ctx_tokens.update(_token_set(ctx))
    if not ctx_tokens:
        return 0.0
    return round(len(gt_tokens & ctx_tokens) / len(gt_tokens), 4)


def compute_answer_correctness(answer: str, ground_truth: str) -> float:
    """Token-level F1 score between generated answer and reference ground truth."""
    ans_tokens = _token_set(answer)
    gt_tokens = _token_set(ground_truth)
    if not ans_tokens or not gt_tokens:
        return 0.0
    overlap = len(ans_tokens & gt_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(ans_tokens)
    recall = overlap / len(gt_tokens)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return round(f1, 4)


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolated percentile (p in [0, 100])."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 2)


def evaluate_pipeline(
    samples: Sequence[EvalSample],
    runner: Callable[[str], Tuple[str, Sequence[str]]],
) -> PipelineMetrics:
    """Run a retrieval/generation callable over samples and compute aggregate metrics.

    `runner(question)` must return `(answer_text, retrieved_context_texts)`.
    """
    if not samples:
        return PipelineMetrics(
            sample_count=0,
            faithfulness=0.0,
            context_recall=0.0,
            answer_correctness=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
        )

    faith_scores: List[float] = []
    recall_scores: List[float] = []
    correct_scores: List[float] = []
    latencies_ms: List[float] = []

    for sample in samples:
        start = time.perf_counter()
        answer, contexts = runner(sample.question)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        latencies_ms.append(elapsed_ms)
        faith_scores.append(compute_faithfulness(answer, contexts))
        recall_scores.append(compute_context_recall(sample.ground_truth, contexts))
        correct_scores.append(compute_answer_correctness(answer, sample.ground_truth))

    n = len(samples)
    return PipelineMetrics(
        sample_count=n,
        faithfulness=round(sum(faith_scores) / n, 4),
        context_recall=round(sum(recall_scores) / n, 4),
        answer_correctness=round(sum(correct_scores) / n, 4),
        p50_latency_ms=percentile(latencies_ms, 50.0),
        p95_latency_ms=percentile(latencies_ms, 95.0),
    )
