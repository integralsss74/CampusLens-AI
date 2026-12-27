"""Transparent, rule-based provisional evaluator for CampusLens AI.

No external LLM judge is used. Every automated score is clearly labeled as
'Provisional (automated heuristic)' so a human reviewer can verify and override it.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

import pandas as pd

from config import REFUSAL_MESSAGE
from src.embeddings import LocalEmbedder
from src.llm import OllamaClient
from src.metrics import measure_memory_mb
from src.rag_pipeline import answer_question
from src.retriever import LocalVectorIndex


def _parse_page_set(value: Any) -> set[int]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return set()
    return {int(x) for x in re.findall(r"\d+", str(value))}


def _keyword_overlap(expected: str, actual: str) -> float:
    stop = {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "into", "of", "in", "to", "a", "an", "is"}
    exp_tokens = {w for w in re.findall(r"[a-zA-Z0-9]+", expected.lower()) if len(w) > 2 and w not in stop}
    act_tokens = {w for w in re.findall(r"[a-zA-Z0-9]+", actual.lower()) if len(w) > 2 and w not in stop}
    if not exp_tokens:
        return 0.0
    return len(exp_tokens & act_tokens) / len(exp_tokens)


def score_row_provisional(
    difficulty: str,
    expected_answer: str,
    expected_pages_str: str,
    actual_answer: str,
    retrieved_pages: List[int],
) -> Dict[str, Any]:
    """Compute a transparent provisional score without an external LLM judge."""
    is_unanswerable = difficulty.strip().lower() == "unanswerable"
    refused = REFUSAL_MESSAGE.lower() in actual_answer.lower()
    exp_pages = _parse_page_set(expected_pages_str)
    ret_pages = set(retrieved_pages)

    if is_unanswerable:
        correctness = 1.0 if refused else 0.0
        hallucination = not refused
        citation_ok = "N/A"
        comment = (
            "Provisional: correctly refused unanswerable question."
            if refused
            else "Provisional: failed to refuse unanswerable question."
        )
    else:
        overlap = _keyword_overlap(expected_answer, actual_answer)
        page_hit = bool(exp_pages & ret_pages) if exp_pages else False
        if refused:
            correctness = 0.0
            hallucination = False
            citation_ok = "False"
            comment = "Provisional: over-refused an answerable question."
        else:
            correctness = 1.0 if overlap >= 0.45 else (0.5 if overlap >= 0.25 else 0.0)
            hallucination = overlap < 0.20 and not page_hit
            citation_ok = "True" if page_hit else "False"
            comment = f"Provisional: keyword overlap={overlap:.2f}, page_hit={page_hit}."

    return {
        "correctness_score": correctness,
        "citation_correctness": citation_ok,
        "hallucination_flag": hallucination,
        "reviewer_comments": comment,
    }


def run_evaluation_experiment(
    questions_df: pd.DataFrame,
    index: LocalVectorIndex,
    embedder: LocalEmbedder,
    llm_client: OllamaClient,
    top_k: int = 3,
    experiment_label: str = "baseline",
) -> pd.DataFrame:
    """Execute every question in questions_df against the local RAG pipeline."""
    rows: List[Dict[str, Any]] = []
    for _, q in questions_df.iterrows():
        q_text = str(q["question"])
        diff = str(q["difficulty"])
        exp_ans = str(q["expected_answer"])
        exp_pages = str(q["expected_source_pages"])

        resp = answer_question(
            question=q_text,
            index=index,
            embedder=embedder,
            llm_client=llm_client,
            top_k=top_k,
        )
        mem = measure_memory_mb()
        scoring = score_row_provisional(
            difficulty=diff,
            expected_answer=exp_ans,
            expected_pages_str=exp_pages,
            actual_answer=resp.answer,
            retrieved_pages=resp.retrieved_pages,
        )

        rows.append(
            {
                "question_id": q["question_id"],
                "difficulty": diff,
                "question": q_text,
                "expected_answer": exp_ans,
                "expected_source_pages": exp_pages,
                "actual_answer": resp.answer,
                "retrieved_source_pages": ", ".join(str(p) for p in resp.retrieved_pages),
                "cited_pages": ", ".join(str(p) for p in resp.cited_pages),
                "response_time_s": round(resp.response_time_s, 3),
                "ram_usage_mb": mem["total_rss_mb"],
                "correctness_score": scoring["correctness_score"],
                "citation_correctness": scoring["citation_correctness"],
                "hallucination_flag": scoring["hallucination_flag"],
                "score_status": "Provisional (automated)",
                "experiment": experiment_label,
                "reviewer_comments": scoring["reviewer_comments"],
            }
        )
    return pd.DataFrame(rows)
