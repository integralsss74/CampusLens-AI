"""Run baseline (chunk=500) and improved (chunk=1000) RAG evaluations.

Saves CSVs and exports the formatted Excel workbook submission/evaluation_results.xlsx.
Never fabricates results: if Ollama or the PDF/index is unavailable, exits clearly
with a pending/error message.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    BASELINE_RESULTS_CSV,
    COMPARISON_SUMMARY_CSV,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_PDF_PATH,
    DEFAULT_TOP_K,
    EVAL_EXCEL_PATH,
    EVAL_QUESTIONS_CSV,
    IMPROVED_CHUNK_SIZE,
    IMPROVED_RESULTS_CSV,
    INDEX_DIR,
    SUBMISSION_DIR,
)
from src.chunking import chunk_pages
from src.document_loader import load_pdf_pages
from src.embeddings import LocalEmbedder
from src.evaluator import run_evaluation_experiment
from src.llm import OllamaClient
from src.metrics import compute_summary_metrics, identify_worst_failures
from src.retriever import LocalVectorIndex


def export_excel(
    questions_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    improved_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    worst_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write all 6 required sheets to evaluation_results.xlsx."""
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    methodology = pd.DataFrame(
        [
            {"Metric / Rule": "Accuracy (%)", "Formula / Rubric": "Correct answers (score >= 1.0) / 25 * 100"},
            {"Metric / Rule": "Hallucination Rate (%)", "Formula / Rubric": "Answers with unsupported factual claims / 25 * 100"},
            {"Metric / Rule": "Average Response Time (s)", "Formula / Rubric": "Total response time / 25"},
            {"Metric / Rule": "Correct Refusal Rate (%)", "Formula / Rubric": "Correctly refused unanswerable questions / 5 * 100"},
            {"Metric / Rule": "Citation Accuracy (%)", "Formula / Rubric": "Correctly supported citations / evaluated citations * 100"},
            {"Metric / Rule": "Scoring Status", "Formula / Rubric": "Provisional (automated heuristic). Requires manual review and approval."},
            {"Metric / Rule": "Controlled Variable", "Formula / Rubric": "Only chunk_size changed: 500 (baseline) -> 1000 (improved). Model, prompt, overlap=100, top_k=3, temperature=0 unchanged."},
        ]
    )

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        questions_df.to_excel(writer, sheet_name="Test Questions", index=False)
        baseline_df.to_excel(writer, sheet_name="Baseline Results", index=False)
        improved_df.to_excel(writer, sheet_name="Improved Results", index=False)
        comparison_df.to_excel(writer, sheet_name="Before vs After", index=False)
        worst_df.to_excel(writer, sheet_name="Worst Three Failures", index=False)
        methodology.to_excel(writer, sheet_name="Scoring Methodology", index=False)


def main() -> None:
    if not EVAL_QUESTIONS_CSV.exists():
        print(f"[ERROR] Missing questions file: {EVAL_QUESTIONS_CSV}")
        sys.exit(1)

    questions_df = pd.read_csv(EVAL_QUESTIONS_CSV)
    llm_client = OllamaClient()
    status = llm_client.check_status()

    if not status.server_running or not status.model_available:
        print("[PENDING] Local Ollama server or target model is not ready.")
        print(f"          Server running : {status.server_running}")
        print(f"          Model available: {status.model_available} ({status.selected_model})")
        print("          Install Ollama, run `ollama pull qwen2.5:1.5b`, and re-run this script.")
        sys.exit(2)

    if not DEFAULT_PDF_PATH.exists():
        print(f"[PENDING] Source PDF missing at {DEFAULT_PDF_PATH}. Run scripts/setup.py first.")
        sys.exit(3)

    pages = load_pdf_pages(DEFAULT_PDF_PATH)
    embedder = LocalEmbedder()

    print("[INFO] Warming up local LLM (recorded separately)...")
    warmup_s = llm_client.warmup()
    print(f"[OK] Warm-up completed in {warmup_s:.2f}s")

    # Experiment 1: Baseline (chunk_size = 500)
    print(f"[1/2] Running Baseline (chunk_size={DEFAULT_CHUNK_SIZE}, overlap={DEFAULT_CHUNK_OVERLAP}, top_k={DEFAULT_TOP_K})")
    base_chunks = chunk_pages(pages, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP)
    base_index = LocalVectorIndex(INDEX_DIR / "eval_baseline_500")
    base_index.build(base_chunks, embedder)
    baseline_df = run_evaluation_experiment(
        questions_df, base_index, embedder, llm_client, top_k=DEFAULT_TOP_K, experiment_label="baseline_500"
    )
    baseline_df.to_csv(BASELINE_RESULTS_CSV, index=False)

    # Experiment 2: Improved (ONLY chunk_size changed to 1000)
    print(f"[2/2] Running Improved (chunk_size={IMPROVED_CHUNK_SIZE}, overlap={DEFAULT_CHUNK_OVERLAP}, top_k={DEFAULT_TOP_K})")
    imp_chunks = chunk_pages(pages, chunk_size=IMPROVED_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP)
    imp_index = LocalVectorIndex(INDEX_DIR / "eval_improved_1000")
    imp_index.build(imp_chunks, embedder)
    improved_df = run_evaluation_experiment(
        questions_df, imp_index, embedder, llm_client, top_k=DEFAULT_TOP_K, experiment_label="improved_1000"
    )
    improved_df.to_csv(IMPROVED_RESULTS_CSV, index=False)

    base_metrics = compute_summary_metrics(baseline_df)
    imp_metrics = compute_summary_metrics(improved_df)
    comparison_df = pd.DataFrame(
        [
            {"metric": k, "baseline_chunk_500": base_metrics[k], "improved_chunk_1000": imp_metrics[k]}
            for k in base_metrics
        ]
    )
    comparison_df.to_csv(COMPARISON_SUMMARY_CSV, index=False)

    worst_df = pd.DataFrame(identify_worst_failures(improved_df, n=3))
    export_excel(questions_df, baseline_df, improved_df, comparison_df, worst_df, EVAL_EXCEL_PATH)
    print(f"[OK] Saved Excel workbook to: {EVAL_EXCEL_PATH}")


if __name__ == "__main__":
    main()
