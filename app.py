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

# Subtle academic SaaS styling
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .tagline { color: #4B5563; font-size: 0.95rem; margin-top: -0.6rem; margin-bottom: 1rem; }
        .metric-note { font-size: 0.8rem; color: #6B7280; }
    </style>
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
    page = st.sidebar.radio(
        "Navigation",
        [
            "Chat Assistant",
            "Document Explorer",
            "Evaluation Dashboard",
            "University Intelligence",
            "System Information",
        ],
    )
    st.sidebar.divider()
    st.sidebar.subheader("Retrieval Settings")
    chunk_size = st.sidebar.selectbox("Chunk size (chars)", [500, 1000], index=0)
    chunk_overlap = st.sidebar.number_input("Chunk overlap (chars)", min_value=0, max_value=300, value=DEFAULT_CHUNK_OVERLAP, step=25)
    top_k = st.sidebar.slider("Top-k passages", min_value=1, max_value=8, value=DEFAULT_TOP_K)
    return page, int(chunk_size), int(chunk_overlap), int(top_k)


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
    if page == "Chat Assistant":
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
