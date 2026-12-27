"""Evaluation metrics and memory profiling helpers for CampusLens AI."""

from __future__ import annotations

import os
from typing import Any, Dict, List

import pandas as pd

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


def measure_memory_mb() -> Dict[str, float]:
    """Measure current Python process RSS and identifiable Ollama process RSS (MB).

    Limitations:
    - Shared library pages may be double-counted across processes.
    - OS page cache and non-Ollama background services are excluded.
    """
    if psutil is None:
        return {"app_rss_mb": 0.0, "ollama_rss_mb": 0.0, "total_rss_mb": 0.0}

    app_rss = 0.0
    ollama_rss = 0.0
    try:
        current_proc = psutil.Process(os.getpid())
        app_rss = current_proc.memory_info().rss / (1024 * 1024)
    except Exception:
        pass

    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" in name and proc.info.get("memory_info") is not None:
                ollama_rss += proc.info["memory_info"].rss / (1024 * 1024)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    return {
        "app_rss_mb": round(app_rss, 2),
        "ollama_rss_mb": round(ollama_rss, 2),
        "total_rss_mb": round(app_rss + ollama_rss, 2),
    }


def compute_summary_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute core RAG evaluation metrics from a results DataFrame.

    Formulas (matching the assignment specification):
        Accuracy (%)            = Correct answers / Total (25) * 100
        Hallucination Rate (%)  = Answers with unsupported claims / Total (25) * 100
        Average Response Time   = Total response time / Total (25)
        Correct Refusal Rate(%) = Correctly refused unanswerable / 5 * 100
        Citation Accuracy (%)   = Correctly supported citations / evaluated citations * 100
    """
    total = len(df)
    if total == 0:
        return {
            "total_questions": 0,
            "accuracy_pct": 0.0,
            "hallucination_rate_pct": 0.0,
            "avg_response_time_s": 0.0,
            "peak_ram_mb": 0.0,
            "correct_refusal_rate_pct": 0.0,
            "citation_accuracy_pct": 0.0,
        }

    correct_vals = pd.to_numeric(df["correctness_score"], errors="coerce").fillna(0)
    halluc_vals = df["hallucination_flag"].astype(str).str.lower().isin(["true", "1", "yes"])
    time_vals = pd.to_numeric(df["response_time_s"], errors="coerce").fillna(0)
    ram_vals = pd.to_numeric(df["ram_usage_mb"], errors="coerce").fillna(0)

    unanswerable = df[df["difficulty"].astype(str).str.lower() == "unanswerable"]
    if len(unanswerable) > 0:
        refusal_correct = (
            pd.to_numeric(unanswerable["correctness_score"], errors="coerce").fillna(0) >= 1.0
        ).sum()
        correct_refusal_rate = (refusal_correct / len(unanswerable)) * 100.0
    else:
        correct_refusal_rate = 0.0

    # Citation accuracy is evaluated only on answerable rows with a citation label
    cit_col = df["citation_correctness"].astype(str).str.lower()
    evaluated_cit = df[cit_col.isin(["true", "false", "1", "0", "yes", "no"])]
    if len(evaluated_cit) > 0:
        cit_ok = evaluated_cit["citation_correctness"].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        ).sum()
        citation_accuracy = (cit_ok / len(evaluated_cit)) * 100.0
    else:
        citation_accuracy = 0.0

    return {
        "total_questions": int(total),
        "accuracy_pct": round(float((correct_vals >= 1.0).sum() / total * 100.0), 2),
        "hallucination_rate_pct": round(float(halluc_vals.sum() / total * 100.0), 2),
        "avg_response_time_s": round(float(time_vals.mean()), 3),
        "peak_ram_mb": round(float(ram_vals.max()), 2),
        "correct_refusal_rate_pct": round(float(correct_refusal_rate), 2),
        "citation_accuracy_pct": round(float(citation_accuracy), 2),
    }


def identify_worst_failures(df: pd.DataFrame, n: int = 3) -> List[Dict[str, Any]]:
    """Return the n worst-scoring rows for failure analysis."""
    if df.empty:
        return []
    work = df.copy()
    work["_score"] = pd.to_numeric(work["correctness_score"], errors="coerce").fillna(0)
    work["_halluc"] = work["hallucination_flag"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    worst = work.sort_values(by=["_score", "_halluc"], ascending=[True, False]).head(n)
    return worst.drop(columns=["_score", "_halluc"]).to_dict(orient="records")
