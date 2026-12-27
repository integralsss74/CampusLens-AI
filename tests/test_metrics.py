"""Unit tests for evaluation metrics calculations."""

import pandas as pd

from src.metrics import compute_summary_metrics


def test_compute_summary_metrics():
    df = pd.DataFrame(
        [
            {
                "difficulty": "easy",
                "correctness_score": 1.0,
                "citation_correctness": "True",
                "hallucination_flag": False,
                "response_time_s": 2.0,
                "ram_usage_mb": 500.0,
            },
            {
                "difficulty": "unanswerable",
                "correctness_score": 1.0,
                "citation_correctness": "N/A",
                "hallucination_flag": False,
                "response_time_s": 1.0,
                "ram_usage_mb": 450.0,
            },
        ]
    )
    metrics = compute_summary_metrics(df)
    assert metrics["accuracy_pct"] == 100.0
    assert metrics["hallucination_rate_pct"] == 0.0
    assert metrics["correct_refusal_rate_pct"] == 100.0
    assert metrics["citation_accuracy_pct"] == 100.0
    assert metrics["avg_response_time_s"] == 1.5
    assert metrics["peak_ram_mb"] == 500.0
