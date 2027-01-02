# CampusLens AI

**Your Campus Knowledge. Your Device. Your Privacy.**

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-0F2A4A?style=flat-square)](https://www.python.org/)
[![Local LLM](https://img.shields.io/badge/LLM-Qwen2.5%201.5B%20(%3C4B)-0D9488?style=flat-square)](https://ollama.com/)
[![Interface](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-334155?style=flat-square)](LICENSE)

CampusLens AI is a fully local Retrieval-Augmented Generation (RAG) assistant that helps students, faculty, and administrators ask questions over large academic PDFs and get concise, source-backed answers—all on a standard Windows laptop with zero cloud APIs.

---

## Quick Start (Run Locally in Under 10 Minutes)

### What You Need
- **OS:** Windows 10 or 11 (no dedicated GPU needed)
- **RAM:** 8 GB recommended (~743 MB peak measured RSS for the app + Ollama during evaluation)
- **Disk Space:** ~3 GB free (if your `C:` drive is tight, you can place portable Ollama and models on `E:\Ollama`)
- **Software:** Python 3.11 / 3.12 / 3.13, Git, and [Ollama](https://ollama.com/)

### Setup & Launch

```powershell
# 1. Clone the repository
git clone https://github.com/integralsss74/CampusLens-AI.git
cd CampusLens-AI

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull the local <4B model (one-time download, ~1 GB)
ollama pull qwen2.5:1.5b

# 5. Download the official AICTE PDF and build the local vector index
python scripts/setup.py
python scripts/build_index.py

# 6. Launch the dashboard
streamlit run app.py --server.fileWatcherType none
```

Open **`http://localhost:8501`** in your browser. If Ollama isn't already running as a background service, start it first in a separate terminal with `ollama serve`.

### Common Troubleshooting
- **`operator torchvision::nms does not exist` (Anaconda):** Run `pip uninstall -y torchvision` (not needed for text embeddings) or use a clean `.venv`.
- **Noisy Streamlit `torchvision` watcher warnings:** Launch with `--server.fileWatcherType none`.
- **Low space on `C:` drive:** Set `setx OLLAMA_MODELS "E:\Ollama\models"` and run the portable `ollama.exe` from `E:\Ollama`.

---

## Table of Contents

- [Problem Statement & Solution](#problem-statement--solution)
- [Assignment Coverage](#assignment-coverage)
- [System Architecture](#system-architecture)
- [Model Evaluation & Before-vs-After Results](#model-evaluation--before-vs-after-results)
- [Three Worst Failures & Proposed Fixes](#three-worst-failures--proposed-fixes)
- [University Ranking & Analysis](#university-ranking--analysis)
- [Repository Structure](#repository-structure)
- [Limitations & Future Improvements](#limitations--future-improvements)
- [Submission Deliverables](#submission-deliverables)

---

## Problem Statement & Solution

Universities publish hundreds of pages of curricula, examination rules, and academic handbooks. Students repeatedly ask the same factual questions, while staff spend hours locating the right clause—and uploading internal documents to cloud AI APIs raises privacy concerns.

**CampusLens AI** solves this with a 100% local pipeline over the official **AICTE Model Curriculum for UG Degree Course in Computer Science and Engineering (2022)** (**214 PDF pages**, `907` indexed chunks at `chunk_size=500`).
- **Official PDF URL:** https://www.aicte.gov.in/sites/default/files/Updated-AICTE%20-%20UG%20CSE.pdf
- **Answers strictly from retrieved passages** and replies `"Information not found in the document."` when evidence is insufficient.
- **Shows page-level evidence** with retrieved pages, verified citations, similarity scores, and expandable passages.

## Assignment Coverage

| Part | Requirement | Location in Repo |
|---|---|---|
| **Part A – Build** | Local <4B LLM, offline RAG over 40+ page PDF, page/passage evidence | `app.py` (6-tab UI with Home page), `config.py`, `src/` |
| **Part B – Measure** | 25 verified questions (10 easy, 10 hard, 5 unanswerable), before/after test, 3 worst failures | `scripts/run_evaluation.py`, `data/evaluation/` |
| **Part C – Data** | Scored ranking of 25 private Indian universities from public data | `data/universities/universities.csv`, `reports/top_5_analysis.md` |
| **Part D – Pitch** | 3-minute demo & pitch outline + 1-page reflection note | `reports/demo_pitch_outline.md` *(PDF/Excel deliverables in Google Drive)* |

## System Architecture

```mermaid
flowchart LR
    A["1. University PDF\n(214 pages)"] --> B["2. Read & Split\ninto short passages"]
    B --> C["3. Save in a Smart\nLocal Search Index"]
    Q["Your Question"] --> D["4. Find the 3 Most\nRelevant Passages"]
    C --> D
    D --> E["5. On-Device AI\nReads Only Those Passages"]
    E --> F["6. Clear Answer +\nExact Page Number"]
```

**In plain English:**
- **No cloud, no data leaks:** Your PDF and your questions never leave your laptop.
- **Looks up before it answers:** Instead of guessing from memory, the AI first finds the 3 most relevant snippets from the official PDF.
- **Shows its proof:** Every answer includes the exact page number and the original passage—and if the answer isn't in the PDF, it honestly says *"Information not found in the document."*

**Tech Stack:** Python, Ollama (`qwen2.5:1.5b`), Sentence Transformers (`all-MiniLM-L6-v2`), FAISS CPU (NumPy fallback), PyMuPDF, Streamlit, Plotly, Pandas, `psutil`, `openpyxl`, ReportLab.

## Model Evaluation & Before-vs-After Results

Evaluated on **25 verified questions** against the 214-page PDF (`10` easy, `10` hard, `5` unanswerable with 0 hits in the PDF) using **hybrid dense + keyword reranking (`0.75 * vector + 0.25 * keyword`)** and **`top_k=5`**. Model warm-up (`3.22s`) was recorded separately. Only **one variable** changed between runs: `chunk_size` from `500` to `1000` characters.

| Metric | Baseline (`chunk_size=500`) | Improved (`chunk_size=1000`) |
|---|---:|---:|
| Accuracy (%) | 40.0% | **44.0%** |
| Hallucination Rate (%) | **0.0%** | **0.0%** |
| Citation Accuracy (%) | **40.0%** | **40.0%** |
| Average Response Time (s) | **2.862s** | 3.298s |
| Peak RAM Usage (MB) | 735.33 MB | **732.23 MB** |
| Correct Refusal Rate (%) | **100.0%** | **100.0%** |

Adding hybrid search and `top_k=5` raised accuracy from the earlier **`28.0%` baseline to `44.0%`** and doubled citation accuracy from **`20.0%` to `40.0%`**, while keeping hallucinations at **`0.0%`** and unanswerable refusal at **`100.0%`**.

## Three Worst Failures & Proposed Fixes

| Case | Expected Page | Retrieved Pages | Why It Failed | Proposed Fix |
|---|---|---|---|---|
| **Q01 (easy):** Degree programme? | `1` | `31, 178, 190` | Dense search missed the short cover page. | Hybrid BM25 + dense retrieval and metadata indexing. |
| **Q02 (easy):** Total credits (`163`)? | `7, 11, 15` | `13, 15, 20` | Retrieved Page `15`, but 1.5B model over-refused on table layout. | Parse PDF tables into clean Markdown before chunking. |
| **Q04 (easy):** Foundational math? | `17, 37, 42` | `95, 122, 199` | Retrieved later syllabus pages instead of overview table. | Hybrid search + lightweight cross-encoder reranking. |

## University Ranking & Analysis

Scored **25 recognized private / deemed-private Indian universities** out of **100 points** using public information (official websites, UGC, and NIRF). These are **estimated product suitability scores**, not official rankings. Ties break alphabetically by `university_name`.

**Top 5:**
1. **BITS Pilani** (Rajasthan) — `93/100`
2. **Vellore Institute of Technology (VIT)** (Tamil Nadu) — `93/100`
3. **Amrita Vishwa Vidyapeetham** (Tamil Nadu) — `91/100`
4. **Manipal Academy of Higher Education (MAHE)** (Karnataka) — `91/100`
5. **SRM Institute of Science and Technology** (Tamil Nadu) — `90/100`

Full dataset, methodology, Top 5 rationale, and native Excel chart: `submission/University_Scoring_Final.xlsx`.

## Repository Structure

```text
CampusLens-AI/
├── app.py                     # 6-tab Streamlit dashboard (incl. Home page)
├── config.py                  # Centralized model, PDF & prompt settings
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT License
├── README.md                  # This file
├── .streamlit/config.toml     # Light Navy & Teal UI theme
├── data/
│   ├── evaluation/            # 25 verified questions & measured CSVs
│   └── universities/          # 25 private Indian universities CSV
├── src/                       # RAG pipeline, hybrid search, metrics, scoring
├── scripts/                   # setup.py, build_index.py, run_evaluation.py
├── tests/                     # Unit tests
└── reports/                   # Research & pitch outlines
```

## Limitations & Future Improvements

- **Current limitations:** Small 1.5B model occasionally omits inline `[Page X]` tags even when grounded (e.g., Page 171 Machine Learning outcomes); dense-only retrieval struggles on cover pages and tables; prototype lacks production auth/RBAC/TLS.
- **Future improvements:** Hybrid BM25 + dense retrieval with cross-encoder reranking, Markdown table extraction, and OCR fallback for scanned PDFs.

## Submission Deliverables

- [x] GitHub repository with a README enabling execution in under 10 minutes (`README.md`).
- [x] Evaluation sheet with all 25 questions, answers, scores, and charts (`submission/Evaluation.xlsx`).
- [x] University scoring sheet with all 25 universities, methodology, and chart (`submission/University_Scoring_Final.xlsx`).
- [x] One-page note covering tools used, time spent, and week-one plan (`submission/Project_Reflection.pdf`).
- [ ] Three-minute demo and pitch video *(add your Google Drive / YouTube link here before submitting)*.
