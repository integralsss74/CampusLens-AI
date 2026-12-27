# Evaluation Report — CampusLens AI

**Status:** Executed locally using `qwen2.5:1.5b` (Ollama) + `all-MiniLM-L6-v2` (CPU) across 25 questions.

> All numbers below are real measured outputs from `data/evaluation/comparison_summary.csv`. No benchmark numbers have been fabricated.

## Experiment Design

| Parameter | Baseline Experiment | Improved Experiment |
|---|---|---|
| Local LLM | `qwen2.5:1.5b` (Ollama) | `qwen2.5:1.5b` (Ollama) |
| Embedding Model | `all-MiniLM-L6-v2` (CPU) | `all-MiniLM-L6-v2` (CPU) |
| **Chunk Size** | **500 characters** | **1000 characters** |
| Chunk Overlap | 100 characters | 100 characters |
| Top-k | 3 | 3 |
| Temperature | 0.0 | 0.0 |
| Questions | 25 (10 easy, 10 hard, 5 unanswerable) | Same 25 questions |

Only **one variable** (`chunk_size`: 500 → 1000) changes between the baseline and improved runs.

## Metrics Formulas

- **Accuracy (%)** = Correct answers (score >= 1.0) / 25 × 100
- **Hallucination Rate (%)** = Answers containing unsupported factual claims / 25 × 100
- **Average Response Time (s)** = Total response time / 25
- **Correct Refusal Rate (%)** = Correctly refused unanswerable questions / 5 × 100
- **Citation Accuracy (%)** = Correctly supported citations / evaluated citations × 100

## Memory Profiling Method & Limitations

Memory usage is sampled with `psutil` as Resident Set Size (RSS) for the Python application process plus any identifiable Ollama process. Shared library pages may be double-counted, and OS disk cache is excluded.

## Results Summary

| Metric | Baseline (chunk=500) | Improved (chunk=1000) |
|---|---|---|
| Total Questions | 25 | 25 |
| Accuracy (%) | 28.0% | 28.0% |
| Hallucination Rate (%) | 4.0% | **0.0%** |
| Average Response Time (s) | **2.851s** | 2.940s |
| Peak RAM (MB) | **714.89 MB** | 743.09 MB |
| Correct Refusal Rate (%) | **100.0%** | **100.0%** |
| Citation Accuracy (%) | 20.0% | 20.0% |

## Key Honest Finding
Increasing `chunk_size` from `500` to `1000` characters kept accuracy flat at **28.0%**, reduced **hallucination rate from 4.0% to 0.0%**, maintained **100.0% Correct Refusal Rate**, and slightly increased average response time (`2.851s → 2.940s`) and peak RAM (`714.89 MB → 743.09 MB`). Verified citation accuracy was **20.0%** in both runs.

## Three Worst Actual Failures (`improved_chunk_1000`)

1. **Q01 (easy) — Document Degree Programme**
   - **Expected:** UG Degree Course in Computer Science and Engineering (Engineering & Technology), 2022 (`Page 1`).
   - **Actual:** `Information not found in the document.`
   - **Retrieved:** Pages `31, 178, 190` (missed `Page 1`).
   - **Why & Next Fix:** Pure dense vector search missed the short cover page. Adding hybrid BM25 + dense retrieval or indexing document metadata directly fixes cover-page queries.

2. **Q02 (easy) — Total Credits (`163`)**
   - **Expected:** 163 credits (`Pages 7, 11, 15`).
   - **Actual:** `Information not found in the document.`
   - **Retrieved:** Pages `13, 15, 20` (did include `Page 15`).
   - **Why & Next Fix:** Over-refusal on a table-heavy page. Extracting PDF tables into clean Markdown (e.g., via `pdfplumber` or PyMuPDF table extraction) helps a 1.5B model read credit totals accurately.

3. **Q04 (easy) — Foundational Mathematics Topics**
   - **Expected:** Linear Algebra, Calculus, Probability, and Statistics (`Pages 17, 37, 42`).
   - **Actual:** `Information not found in the document.`
   - **Retrieved:** Pages `95, 122, 199` (missed `17, 37, 42`).
   - **Why & Next Fix:** Vocabulary/semantic mismatch retrieved later syllabus pages instead of the overview table. Hybrid search + a lightweight cross-encoder reranker would raise top-k recall.

## How to Run the Evaluation

```powershell
python scripts/setup.py
python scripts/build_index.py --chunk-size 500
ollama pull qwen2.5:1.5b
python scripts/run_evaluation.py
```
