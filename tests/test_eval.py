"""Unit tests for RAGAS-style evaluation metrics."""

import unittest

from src.evaluation.ragas_eval import (
    EvalSample,
    compute_answer_correctness,
    compute_context_recall,
    compute_faithfulness,
    evaluate_pipeline,
    percentile,
)


class TestEvaluationMetrics(unittest.TestCase):
    def test_faithfulness_and_recall_bounds(self):
        contexts = ["BM25Okapi uses k1 term saturation and b length normalization."]
        answer = "BM25Okapi uses k1 saturation."
        gt = "BM25Okapi uses k1 term saturation and b normalization."

        self.assertEqual(compute_faithfulness(answer, contexts), 1.0)
        self.assertEqual(compute_context_recall(gt, contexts), 1.0)
        self.assertGreater(compute_answer_correctness(answer, gt), 0.7)

    def test_percentile_calculation(self):
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0), 30.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95.0), 48.0)

    def test_evaluate_pipeline_aggregates_metrics(self):
        samples = [
            EvalSample("What is RRF?", "Reciprocal Rank Fusion combines ranked lists."),
        ]

        def runner(_q: str):
            return (
                "Reciprocal Rank Fusion combines ranked lists.",
                ["Reciprocal Rank Fusion combines ranked lists with k=60."],
            )

        metrics = evaluate_pipeline(samples, runner)
        self.assertEqual(metrics.sample_count, 1)
        self.assertEqual(metrics.faithfulness, 1.0)
        self.assertEqual(metrics.context_recall, 1.0)
        self.assertEqual(metrics.answer_correctness, 1.0)
        self.assertGreaterEqual(metrics.p95_latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
