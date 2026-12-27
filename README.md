# CampusLens AI

**Your Campus Knowledge. Your Device. Your Privacy.**

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-0F2A4A?style=flat-square)](https://www.python.org/)
[![Local LLM](https://img.shields.io/badge/LLM-Qwen2.5%201.5B%20(%3C4B)-0D9488?style=flat-square)](https://ollama.com/)
[![Interface](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-334155?style=flat-square)](LICENSE)

## Table of Contents

1. [Project Title](#1-project-title)
2. [Project Overview](#2-project-overview)
3. [Problem Statement](#3-problem-statement)
4. [Key Features](#4-key-features)
5. [Assignment Coverage (Part A, B, C and D)](#5-assignment-coverage-part-a-b-c-and-d)
6. [System Architecture](#6-system-architecture)
7. [Technology Stack](#7-technology-stack)
8. [How It Works](#8-how-it-works)
9. [Local Installation and Setup](#9-local-installation-and-setup)
10. [How to Run the Application](#10-how-to-run-the-application)
11. [Project Demonstration Screenshots](#11-project-demonstration-screenshots)
12. [Model Evaluation and Results](#12-model-evaluation-and-results)
13. [Before-and-After Performance Comparison](#13-before-and-after-performance-comparison)
14. [Three Major Failure Cases and Improvements](#14-three-major-failure-cases-and-improvements)
15. [University Ranking and Analysis](#15-university-ranking-and-analysis)
16. [Demo and Pitch Video](#16-demo-and-pitch-video)
17. [Repository Structure](#17-repository-structure)
18. [Limitations and Future Improvements](#18-limitations-and-future-improvements)
19. [Submission Deliverables](#19-submission-deliverables)

---

## 1. Project Title

**CampusLens AI** — A fully local, privacy-focused Retrieval-Augmented Generation (RAG) assistant built for the **Reducate.ai AI and Data Science Internship Assignment**.

## 2. Project Overview

CampusLens AI lets students, faculty, and administrators ask questions over large academic PDFs and receive concise, source-backed answers with page-level evidence. Every step—PDF parsing, chunking, embedding, vector search, and language model inference—runs locally on a Windows laptop using an open-source model strictly under 4B parameters (`qwen2.5:1.5b` via Ollama).

- **Source Document:** AICTE Model Curriculum for UG Degree Course in Computer Science and Engineering (2022), **214 PDF pages** (`907` indexed chunks at `chunk_size=500`).
- **Official PDF URL:** https://www.aicte.gov.in/sites/default/files/Updated-AICTE%20-%20UG%20CSE.pdf

## 3. Problem Statement

Universities publish hundreds of pages of curricula, examination rules, and academic handbooks. Students repeatedly ask the same factual questions, and staff spend hours locating the right clause. Sending internal institutional documents to external cloud AI APIs introduces privacy and governance concerns.

## 4. Key Features

- **100% Local Inference:** Uses `qwen2.5:1.5b` via Ollama (`localhost:11434`) with no paid or cloud APIs.
- **Grounded Answers & Safe Refusal:** Answers strictly from retrieved PDF passages and replies `"Information not found in the document."` when evidence is insufficient.
- **Page-Level Evidence:** Displays retrieved pages, verified inline citations, similarity scores, and expandable supporting passages.
- **5-View Streamlit Dashboard:** Chat Assistant, Document Explorer, Evaluation Dashboard, University Intelligence, and System Information.
- **Reproducible Evaluation & Market Scoring:** Includes 25 verified PDF test questions and a 25-university suitability ranking.

## 5. Assignment Coverage (Part A, B, C and D)

| Part | Requirement | Implementation in Repository |
|---|---|---|
| **Part A – Build** | Local <4B LLM, offline RAG over 40+ page PDF, page/passage evidence | `app.py`, `config.py`, `src/`, 214-page AICTE CSE PDF |
| **Part B – Measure** | 25 questions (10 easy, 10 hard, 5 unanswerable), before/after test, 3 worst failures | `scripts/run_evaluation.py`, `data/evaluation/`, `submission/Evaluation_Sheet.xlsx` |
| **Part C – Data** | Scored ranking of 25 private Indian universities from public data | `data/universities/universities.csv`, `submission/university_scoring.xlsx`, `submission/University_Analysis.pdf` |
| **Part D – Pitch** | 3-minute demo & pitch for a Vice Chancellor / CTO + 1-page reflection | `submission/Project_Reflection.pdf`, `reports/demo_pitch_outline.md` |

## 6. System Architecture

```mermaid
flowchart LR
    A["214-Page Academic PDF"] --> B["PyMuPDF Text Extraction"]
    B --> C["Page-Aware Overlapping Chunker"]
    C --> D["Local Embeddings (all-MiniLM-L6-v2)"]
    D --> E["Local Vector Index (FAISS / NumPy)"]
    Q["User Question"] --> D
    E --> F["Top-3 Cosine Similarity Retrieval"]
    F --> G["Ollama Local LLM (qwen2.5:1.5b)"]
    G --> H["Grounded Answer + Verified Citation"]
```

## 7. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Local LLM | **Ollama** + `qwen2.5:1.5b` (1.5B params) | Offline text generation (<4B constraint) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim CPU text embeddings |
| Vector Index | `faiss-cpu` (with exact NumPy fallback) | Local cosine similarity search |
| Document Parsing | **PyMuPDF** (`pymupdf`) | Page-preserving PDF extraction |
| Web Dashboard | **Streamlit** + **Plotly** | Interactive UI and charts |
| Data & Reporting | `pandas`, `numpy`, `psutil`, `openpyxl`, `reportlab` | Evaluation, RAM profiling, Excel & PDF exports |

## 8. How It Works

1. **Extract:** PyMuPDF reads all 214 pages while preserving original 1-indexed page numbers.
2. **Chunk:** Each page is split into overlapping chunks (`chunk_size=500` or `1000`, `chunk_overlap=100`) so every chunk belongs to one exact page.
3. **Embed & Index:** `all-MiniLM-L6-v2` encodes chunks into L2-normalized vectors stored in `data/index/`.
4. **Retrieve:** For each question, the top-3 closest chunks are fetched by cosine similarity.
5. **Generate & Verify:** `qwen2.5:1.5b` (`temperature=0.0`) answers strictly from those passages, cites `[Page X]`, or returns `"Information not found in the document."` Citation filtering keeps only pages that were retrieved and share supporting terms with the answer.

## 9. Local Installation and Setup

### Hardware & Prerequisites
- **OS:** Windows 10/11 (no dedicated GPU required)
- **RAM:** 8 GB minimum recommended (~743 MB peak measured RSS for app + Ollama during evaluation)
- **Disk:** ~3 GB free (for model weights, embeddings, and Python packages; portable Ollama can be placed on `E:\Ollama` if `C:` is full)
- **Software:** Python 3.11 / 3.12 / 3.13, Git, and [Ollama](https://ollama.com/)

### Setup Commands (Under 10 Minutes After Model Download)

```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/CampusLens-AI.git
cd CampusLens-AI

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull the local <4B model (one-time download)
ollama pull qwen2.5:1.5b

# 5. Download the PDF (if not already present) and build the local vector index
python scripts/setup.py
python scripts/build_index.py
```

### Common Troubleshooting
- **`operator torchvision::nms does not exist` (Anaconda):** Run `pip uninstall -y torchvision` (not needed for text embeddings) or use a clean `.venv`.
- **Noisy Streamlit `torchvision` watcher warnings:** Launch with `--server.fileWatcherType none`.
- **Low space on `C:` drive:** Set `setx OLLAMA_MODELS "E:\Ollama\models"` and run the portable `ollama.exe` from `E:\Ollama`.

## 10. How to Run the Application

```powershell
# Terminal 1: Start local Ollama server (if not running as a background service)
ollama serve

# Terminal 2: Launch the Streamlit dashboard
streamlit run app.py --server.fileWatcherType none
```

**Expected Output:** Streamlit opens `http://localhost:8501` showing the 5 sidebar tabs (**Chat Assistant**, **Document Explorer**, **Evaluation Dashboard**, **University Intelligence**, **System Information**).

To rerun the controlled evaluation experiments:
```powershell
python scripts/run_evaluation.py
```

## 11. Project Demonstration Screenshots

Add screenshots captured from `http://localhost:8501` into an `assets/` folder if desired:
- Chat Assistant — Grounded answer (e.g., *Machine Learning learning outcomes*, Page 171)
- Chat Assistant — Safe refusal (*"Information not found in the document."*)
- Document Explorer — 214 pages, 907 chunks
- Evaluation Dashboard — Baseline vs Improved chart
- University Intelligence — Top 5 private universities chart & filters

## 12. Model Evaluation and Results

Evaluated using **25 verified questions** against the 214-page PDF (`data/evaluation/evaluation_questions.csv`): **10 easy**, **10 hard**, and **5 unanswerable** (verified 0 hits across all 214 pages). Model warm-up (`10.49s`) was recorded separately.

| Metric | Baseline (`chunk_size=500`) | Improved (`chunk_size=1000`) |
|---|---:|---:|
| Total Questions | 25 | 25 |
| Accuracy (%) | 28.0% | 28.0% |
| Hallucination Rate (%) | 4.0% | **0.0%** |
| Average Response Time (s) | **2.851s** | 2.940s |
| Peak RAM Usage (MB) | **714.89 MB** | 743.09 MB |
| Correct Refusal Rate (%) | **100.0%** | **100.0%** |
| Citation Accuracy (%) | 20.0% | 20.0% |

*RAM is sampled via `psutil` as Resident Set Size (RSS) for the Python app plus identifiable Ollama processes. Shared library pages may be double-counted.*

## 13. Before-and-After Performance Comparison

Only **one variable** changed between experiments: `chunk_size` from `500` to `1000` characters. Model (`qwen2.5:1.5b`), prompt, `chunk_overlap=100`, `top_k=3`, and `temperature=0.0` stayed identical.

- **What improved:** Hallucination rate dropped from **`4.0%` to `0.0%`**, meaning the model stopped making unsupported claims.
- **What stayed steady:** Accuracy (`28.0%`), verified citation accuracy (`20.0%`), and perfect unanswerable refusal (`100.0%`).
- **Trade-off:** Average response time increased slightly (`2.851s → 2.940s`) and peak RAM increased by `28.20 MB`.

## 14. Three Major Failure Cases and Improvements

| Case | Expected Page | Retrieved Pages | Why It Failed | Proposed Fix |
|---|---|---|---|---|
| **Q01 (easy):** Degree programme? | `1` | `31, 178, 190` | Dense search missed the short cover page. | Hybrid BM25 + dense retrieval and metadata indexing. |
| **Q02 (easy):** Total credits (`163`)? | `7, 11, 15` | `13, 15, 20` | Retrieved Page `15`, but 1.5B model over-refused on table layout. | Parse PDF tables into clean Markdown before chunking. |
| **Q04 (easy):** Foundational math? | `17, 37, 42` | `95, 122, 199` | Retrieved later syllabus pages instead of overview table. | Hybrid search + lightweight cross-encoder reranking. |

## 15. University Ranking and Analysis

Twenty-five recognized private / deemed-private Indian universities were scored out of **100 points** using public information (official websites, UGC, and NIRF). These are **estimated product suitability scores**, not official rankings. Ties break alphabetically by `university_name`.

| Criterion | Max Points |
|---|---:|
| AI & technology academic programmes | 25 |
| Digital infrastructure & tech adoption | 20 |
| Student population & institutional scale | 20 |
| AI research & innovation ecosystem | 15 |
| Industry collaboration | 10 |
| Institutional quality & accreditation | 10 |

**Top 5 Ranked Universities:**
1. **BITS Pilani** (Rajasthan) — `93/100`
2. **Vellore Institute of Technology (VIT)** (Tamil Nadu) — `93/100`
3. **Amrita Vishwa Vidyapeetham** (Tamil Nadu) — `91/100`
4. **Manipal Academy of Higher Education (MAHE)** (Karnataka) — `91/100`
5. **SRM Institute of Science and Technology** (Tamil Nadu) — `90/100`

Full dataset and rationale: `submission/university_scoring.xlsx` and `submission/University_Analysis.pdf`.

## 16. Demo and Pitch Video

- **Target Audience:** University Vice Chancellor / Enterprise CTO
- **Focus:** Problem of fragmented PDFs, live grounded answer, live safe refusal, real evaluation metrics, on-device privacy benefits, and a 4-week pilot proposal.
- **Video Link:** *(Add your uploaded Google Drive / YouTube link before submitting)*

## 17. Repository Structure

```text
CampusLens-AI/
├── app.py                     # 5-view Streamlit dashboard
├── config.py                  # Centralized model, PDF & prompt settings
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT License
├── README.md                  # This file
├── data/
│   ├── documents/             # 214-page AICTE UG CSE PDF
│   ├── evaluation/            # 25 verified questions & measured CSVs
│   └── universities/          # 25 private Indian universities CSV
├── src/                       # RAG pipeline, metrics, evaluator, scoring
├── scripts/                   # setup.py, build_index.py, run_evaluation.py
├── tests/                     # Unit tests (chunking, retrieval, citations, metrics)
├── reports/                   # Supporting research & outlines
└── submission/                # Final PDFs and Excel workbooks
```

## 18. Limitations and Future Improvements

**Current Limitations (Actual Prototype):**
- Small 1.5B model occasionally omits inline `[Page X]` tags even when grounded (e.g., Page 171 Machine Learning outcomes).
- Pure dense retrieval struggles with cover pages and complex PDF tables.
- Local prototype does not include production auth, RBAC, TLS, or security auditing.

**Proposed Future Improvements:**
- Hybrid BM25 + dense retrieval with a cross-encoder reranker.
- Table-aware Markdown extraction before chunking.
- OCR fallback for scanned academic PDFs.

## 19. Submission Deliverables

- [x] GitHub repository with a README that enables execution in under 10 minutes (`README.md`).
- [x] Evaluation sheet containing all 25 questions, answers and scores (`submission/Evaluation_Sheet.xlsx`).
- [x] University scoring sheet containing all 25 universities and their scores (`submission/university_scoring.xlsx`).
- [ ] Three-minute demo and pitch video *(to be recorded and linked above)*.
- [x] One-page note covering tools used, time spent and what I would build in week one (`submission/Project_Reflection.pdf`).
