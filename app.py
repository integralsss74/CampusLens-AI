"""CampusLens AI — Streamlit Dashboard.

Your Campus Knowledge. Your Device. Your Privacy.
Fully local RAG assistant using Ollama (<4B model), Sentence Transformers,
and a local vector index over an official academic PDF.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import (
    BASELINE_RESULTS_CSV,
    COMPARISON_SUMMARY_CSV,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LLM_MODEL,
    DEFAULT_PDF_PATH,
    DEFAULT_TOP_K,
    DOCUMENT_SOURCE_URL,
    DOCUMENT_TITLE,
    EMBEDDING_MODEL_NAME,
    IMPROVED_RESULTS_CSV,
    INDEX_DIR,
    LLM_PARAMETER_LABEL,
    UNIVERSITIES_CSV,
)
from src.document_loader import load_pdf_pages
from src.embeddings import LocalEmbedder
from src.llm import OllamaClient
from src.metrics import compute_summary_metrics, measure_memory_mb
from src.rag_pipeline import answer_question
from src.retriever import LocalVectorIndex
from src.university_scoring import WEIGHTS, score_and_rank_universities

st.set_page_config(
    page_title="CampusLens AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern light academic SaaS styling (Navy #0F2A4A + Teal #0D9488)
st.markdown(
    """
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #F0F9FF 0%, #F8FAFC 50%, #F0FDFA 100%);
}
.block-container {
    padding-top: 3.2rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
}
.hero-banner {
    background: linear-gradient(135deg, #0F2A4A 0%, #0D9488 100%);
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    color: #FFFFFF;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 14px rgba(15, 42, 74, 0.16);
}
.hero-banner h1 { color: #FFFFFF !important; font-size: 1.65rem; margin: 0; font-weight: 700; line-height: 1.25; }
.hero-banner p { color: #E2E8F0 !important; font-size: 0.92rem; margin: 0.3rem 0 0 0; }
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #0D9488;
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
    box-shadow: 0 2px 8px rgba(15, 42, 74, 0.06);
    min-width: 0;
}
div[data-testid="stMetricLabel"] {
    font-size: 0.82rem !important;
    white-space: normal !important;
    line-height: 1.2 !important;
}
div[data-testid="stMetricValue"] {
    font-size: 1.35rem !important;
    white-space: nowrap !important;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F2A4A 0%, #115E59 100%);
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #F8FAFC !important;
}
div.stButton > button {
    background: #FFFFFF;
    color: #0F2A4A;
    border: 1.5px solid #0D9488;
    border-radius: 8px;
    font-weight: 600;
}
div.stButton > button:hover {
    background: #0D9488;
    color: #FFFFFF;
    border-color: #0D9488;
}
.tagline { color: #475569; font-size: 0.95rem; margin-top: -0.4rem; margin-bottom: 1rem; }
.metric-note { font-size: 0.8rem; color: #64748B; }
.info-card {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #0D9488;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    box-shadow: 0 2px 8px rgba(15, 42, 74, 0.05);
    margin-bottom: 0.8rem;
}
.info-card h3 { color: #0F2A4A; font-size: 1.02rem; margin: 0 0 0.35rem 0; font-weight: 700; }
.info-card p { color: #475569; font-size: 0.88rem; margin: 0; line-height: 1.45; }
.step-badge {
    display: inline-block;
    background: #CCFBF1;
    color: #0F766E;
    font-weight: 700;
    font-size: 0.75rem;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    margin-bottom: 0.4rem;
}
</style>
<div class="hero-banner">
<h1>CampusLens AI</h1>
<p>Your Campus Knowledge. Your Device. Your Privacy. &nbsp;|&nbsp; Fully Local RAG Assistant</p>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_embedder() -> LocalEmbedder:
    return LocalEmbedder(EMBEDDING_MODEL_NAME)


@st.cache_resource(show_spinner=False)
def load_index() -> LocalVectorIndex | None:
    idx = LocalVectorIndex(INDEX_DIR)
    if idx.exists():
        idx.load()
        return idx
    return None


@st.cache_data(show_spinner=False)
def load_cached_pages():
    if DEFAULT_PDF_PATH.exists():
        return load_pdf_pages(DEFAULT_PDF_PATH)
    return []


def render_sidebar() -> tuple[str, int, int, int]:
    st.sidebar.title("CampusLens AI")
    st.sidebar.caption("Your Campus Knowledge. Your Device. Your Privacy.")
    nav_options = [
        "Home",
        "Chat Assistant",
        "Document Explorer",
        "Evaluation Dashboard",
        "University Intelligence",
        "System Information",
    ]
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"
    current_idx = nav_options.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in nav_options else 0
    page = st.sidebar.radio("Navigation", nav_options, index=current_idx)
    st.session_state["nav_page"] = page
    st.sidebar.divider()
    st.sidebar.subheader("Retrieval Settings")
    chunk_size = st.sidebar.selectbox("Chunk size (chars)", [500, 1000], index=0)
    chunk_overlap = st.sidebar.number_input("Chunk overlap (chars)", min_value=0, max_value=300, value=DEFAULT_CHUNK_OVERLAP, step=25)
    top_k = st.sidebar.slider("Top-k passages", min_value=1, max_value=8, value=DEFAULT_TOP_K)
    return page, int(chunk_size), int(chunk_overlap), int(top_k)


def render_home() -> None:
    st.markdown("## Welcome to CampusLens AI")
    st.markdown(
        '<p class="tagline">An offline, privacy-first Retrieval-Augmented Generation (RAG) assistant '
        'for the 214-page AICTE UG CSE Model Curriculum — zero cloud APIs, full source transparency.</p>',
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.4, 1.5, 3.1])
    if cta1.button("Launch Chat Assistant", use_container_width=True):
        st.session_state["nav_page"] = "Chat Assistant"
        st.rerun()
    if cta2.button("View Evaluation Results", use_container_width=True):
        st.session_state["nav_page"] = "Evaluation Dashboard"
        st.rerun()

    st.markdown("### How It Works")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            '<div class="info-card"><span class="step-badge">STEP 1</span>'
            '<h3>Index Locally</h3>'
            '<p>PyMuPDF extracts all 214 pages, splits them into page-aware chunks, and stores '
            'all-MiniLM-L6-v2 embeddings in a local FAISS index.</p></div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            '<div class="info-card"><span class="step-badge">STEP 2</span>'
            '<h3>Retrieve Proof</h3>'
            '<p>Hybrid dense + keyword reranking fetches the top-k most relevant passages '
            'matching your question directly from the official PDF.</p></div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            '<div class="info-card"><span class="step-badge">STEP 3</span>'
            '<h3>Answer Safely</h3>'
            '<p>Qwen2.5 1.5B (Ollama) answers strictly from those passages with page references '
            'or replies "Information not found in the document."</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Explore Modules")
    f1, f2 = st.columns(2)
    with f1:
        st.markdown(
            '<div class="info-card"><h3>Chat Assistant</h3>'
            '<p>Ask natural questions, inspect supporting passages, view similarity scores, '
            'and track response times completely offline.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="info-card"><h3>Evaluation Dashboard</h3>'
            '<p>Controlled baseline vs improved experiment across 25 verified questions '
            '(10 easy, 10 hard, 5 unanswerable) with Plotly charts.</p></div>',
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            '<div class="info-card"><h3>Document Explorer</h3>'
            '<p>Browse all 214 extracted pages, search across the entire curriculum, '
            'and verify original PDF passages instantly.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="info-card"><h3>University Intelligence</h3>'
            '<p>Weighted 100-point suitability scoring for 25 recognized private Indian '
            'universities with state and minimum-score filters.</p></div>',
            unsafe_allow_html=True,
        )


def render_chat(top_k: int) -> None:
    st.title("Chat Assistant")
    st.markdown('<p class="tagline">Ask grounded questions about the official AICTE Model Curriculum for UG Degree Course in Computer Science and Engineering (214 pages).</p>', unsafe_allow_html=True)

    index = load_index()
    llm_client = OllamaClient(model=DEFAULT_LLM_MODEL)
    status = llm_client.check_status()

    if index is None:
        st.warning(
            "No local vector index found yet. Download the PDF with `python scripts/setup.py` "
            "and build the index with `python scripts/build_index.py`."
        )
    if not status.server_running:
        st.info(
            "Local Ollama server is not currently running. Start Ollama and pull the model "
            f"(`ollama pull {DEFAULT_LLM_MODEL}`) to generate answers locally."
        )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    col_examples, col_clear = st.columns([5, 1])
    with col_examples:
        st.caption("Suggested example questions:")
        examples = [
            "What is the total number of credits in the AICTE AI & DS model curriculum?",
            "Which core Mathematics topics are covered in the curriculum?",
            "Does the curriculum include mandatory industry internships?",
            "What is the hostel mess fee per semester at IIT Bombay?",
        ]
        ex_cols = st.columns(2)
        chosen_example = None
        for i, q in enumerate(examples):
            if ex_cols[i % 2].button(q, key=f"ex_{i}", use_container_width=True):
                chosen_example = q
    with col_clear:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                meta = msg["meta"]
                st.caption(
                    f"Pages retrieved: {meta['retrieved_pages']} | "
                    f"Pages cited: {meta['cited_pages'] or 'None'} | "
                    f"Response time: {meta['response_time_s']:.2f}s"
                )
                with st.expander("View supporting passages"):
                    for rank, item in enumerate(meta["passages"], start=1):
                        st.markdown(
                            f"**Passage {rank} — Page {item['page_number']} "
                            f"(chunk `{item['chunk_id']}`, similarity `{item['score']:.3f}`)**"
                        )
                        st.text(item["text"])

    user_query = st.chat_input("Ask a question about the academic document...") or chosen_example
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            if index is None:
                reply = "Index not built yet. Run `python scripts/build_index.py` first."
                st.warning(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            elif not status.server_running or not status.model_available:
                reply = (
                    f"Local LLM `{DEFAULT_LLM_MODEL}` is not available via Ollama. "
                    "Ensure Ollama is running and the model is pulled."
                )
                st.warning(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            else:
                with st.spinner("Searching local index and generating grounded answer..."):
                    resp = answer_question(
                        question=user_query,
                        index=index,
                        embedder=get_embedder(),
                        llm_client=llm_client,
                        top_k=top_k,
                    )
                st.markdown(resp.answer)
                meta = {
                    "retrieved_pages": resp.retrieved_pages,
                    "cited_pages": resp.cited_pages,
                    "response_time_s": resp.response_time_s,
                    "passages": [
                        {
                            "page_number": r.chunk.page_number,
                            "chunk_id": r.chunk.chunk_id,
                            "score": r.score,
                            "text": r.chunk.text,
                        }
                        for r in resp.retrieved
                    ],
                }
                st.caption(
                    f"Pages retrieved: {meta['retrieved_pages']} | "
                    f"Pages cited: {meta['cited_pages'] or 'None'} | "
                    f"Response time: {meta['response_time_s']:.2f}s"
                )
                with st.expander("View supporting passages"):
                    for rank, item in enumerate(meta["passages"], start=1):
                        st.markdown(
                            f"**Passage {rank} — Page {item['page_number']} "
                            f"(chunk `{item['chunk_id']}`, similarity `{item['score']:.3f}`)**"
                        )
                        st.text(item["text"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": resp.answer, "meta": meta}
                )


def render_document_explorer() -> None:
    st.title("Document Explorer")
    pages = load_cached_pages()
    index = load_index()

    st.markdown(f"**Document Title:** {DOCUMENT_TITLE}")
    st.markdown(f"**Official Source URL:** [{DOCUMENT_SOURCE_URL}]({DOCUMENT_SOURCE_URL})")

    c1, c2 = st.columns(2)
    c1.metric("Total Pages", len(pages) if pages else "PDF not downloaded")
    c2.metric("Total Indexed Chunks", len(index.chunks) if index else "Not indexed")

    if not pages:
        st.info("Download the PDF using `python scripts/setup.py` to browse extracted text.")
        return

    search_term = st.text_input("Search extracted text across all pages")
    if search_term:
        matches = [p for p in pages if search_term.lower() in p.text.lower()]
        st.caption(f"Found {len(matches)} page(s) containing `{search_term}`.")
        for p in matches[:15]:
            with st.expander(f"Page {p.page_number}"):
                st.text(p.text[:2500])
    else:
        page_num = st.number_input("Select page number", min_value=1, max_value=len(pages), value=1)
        st.subheader(f"Extracted Text — Page {page_num}")
        st.text_area("Page Content", pages[page_num - 1].text, height=420)


def render_evaluation_dashboard() -> None:
    st.title("Evaluation Dashboard")
    if not BASELINE_RESULTS_CSV.exists() or not IMPROVED_RESULTS_CSV.exists():
        st.warning(
            "Evaluation experiments have not been executed yet (pending local Ollama + model setup). "
            "No benchmark numbers are fabricated. Run `python scripts/run_evaluation.py` once Ollama is ready."
        )
        return

    base_df = pd.read_csv(BASELINE_RESULTS_CSV)
    imp_df = pd.read_csv(IMPROVED_RESULTS_CSV)
    base_m = compute_summary_metrics(base_df)
    imp_m = compute_summary_metrics(imp_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy (Improved)", f"{imp_m['accuracy_pct']}%", f"{imp_m['accuracy_pct'] - base_m['accuracy_pct']:+.1f}%")
    c2.metric("Hallucination Rate", f"{imp_m['hallucination_rate_pct']}%", f"{imp_m['hallucination_rate_pct'] - base_m['hallucination_rate_pct']:+.1f}%")
    c3.metric("Avg Response Time", f"{imp_m['avg_response_time_s']}s", f"{imp_m['avg_response_time_s'] - base_m['avg_response_time_s']:+.2f}s")
    c4.metric("Peak RAM Usage", f"{imp_m['peak_ram_mb']} MB")
    c5.metric("Correct Refusal Rate", f"{imp_m['correct_refusal_rate_pct']}%")

    if COMPARISON_SUMMARY_CSV.exists():
        comp_df = pd.read_csv(COMPARISON_SUMMARY_CSV)
        st.subheader("Before vs After (chunk_size 500 vs 1000)")
        st.dataframe(comp_df, use_container_width=True)

        chart_df = comp_df[comp_df["metric"].isin(["accuracy_pct", "hallucination_rate_pct", "correct_refusal_rate_pct", "citation_accuracy_pct"])]
        melted = chart_df.melt(id_vars="metric", var_name="experiment", value_name="score")
        fig = px.bar(melted, x="metric", y="score", color="experiment", barmode="group", title="Baseline vs Improved Metrics (%)")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Question-wise Results (Improved)")
    st.dataframe(imp_df, use_container_width=True)


def render_university_dashboard() -> None:
    st.title("University Market Intelligence")
    st.caption(
        "Estimated product suitability scores for CampusLens AI across 25 recognised private universities in India. "
        "These scores are NOT official university rankings or confirmed buying intent."
    )

    if not UNIVERSITIES_CSV.exists():
        st.warning("University dataset (`data/universities/universities.csv`) not found.")
        return

    raw_df = pd.read_csv(UNIVERSITIES_CSV)
    df = score_and_rank_universities(raw_df)

    states = ["All"] + sorted(df["state"].dropna().unique().tolist())
    f1, f2 = st.columns(2)
    selected_state = f1.selectbox("Filter by State", states)
    min_score = f2.slider("Minimum Total Score", 0, 100, 0)

    filtered = df[df["total_score"] >= min_score]
    if selected_state != "All":
        filtered = filtered[filtered["state"] == selected_state]

    st.subheader("Top 5 Private Universities (Suitability Score)")
    top5 = df.head(5)
    fig_top5 = px.bar(
        top5,
        x="total_score",
        y="university_name",
        orientation="h",
        color="state",
        title="Top 5 Ranked Private Universities (out of 100)",
    )
    fig_top5.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_top5, use_container_width=True)

    st.subheader("Score Breakdown Weights")
    st.json(WEIGHTS)

    st.subheader(f"Filtered Universities ({len(filtered)})")
    display_cols = [
        "rank",
        "university_name",
        "city",
        "state",
        "total_score",
        "score_ai_programmes",
        "score_digital_infra",
        "score_student_scale",
        "score_ai_research",
        "score_industry_collab",
        "score_accreditation",
        "official_website",
        "source_urls",
    ]
    existing_cols = [c for c in display_cols if c in filtered.columns]
    st.dataframe(filtered[existing_cols], use_container_width=True)


def render_system_info() -> None:
    st.title("System Information")
    mem = measure_memory_mb()
    status = OllamaClient(model=DEFAULT_LLM_MODEL).check_status()
    index = load_index()

    c1, c2, c3 = st.columns(3)
    c1.metric("Local Model", DEFAULT_LLM_MODEL)
    c2.metric("Parameter Count", LLM_PARAMETER_LABEL)
    c3.metric("Current App RAM", f"{mem['app_rss_mb']} MB")

    st.markdown(f"**Embedding Model:** `{EMBEDDING_MODEL_NAME}`")
    st.markdown(f"**Ollama Server Status:** {'Running' if status.server_running else 'Not running'}")
    st.markdown(f"**Model Available Locally:** {'Yes' if status.model_available else 'No'}")
    st.markdown(f"**Document Index Status:** {'Ready (' + str(len(index.chunks)) + ' chunks)' if index else 'Not built'}")
    st.markdown(f"**PDF Present:** {'Yes' if DEFAULT_PDF_PATH.exists() else 'No'}")
    st.markdown(
        '<p class="metric-note">Note: RSS memory is sampled via psutil for the Python app and identifiable Ollama processes. '
        "Shared pages may be double-counted and OS disk cache is excluded.</p>",
        unsafe_allow_html=True,
    )


def main() -> None:
    page, _, _, top_k = render_sidebar()
    if page == "Home":
        render_home()
    elif page == "Chat Assistant":
        render_chat(top_k=top_k)
    elif page == "Document Explorer":
        render_document_explorer()
    elif page == "Evaluation Dashboard":
        render_evaluation_dashboard()
    elif page == "University Intelligence":
        render_university_dashboard()
    elif page == "System Information":
        render_system_info()


if __name__ == "__main__":
    main()
