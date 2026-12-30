import html
import requests
import streamlit as st

st.set_page_config(page_title="Hybrid RAG | Verified Citations", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #1a1033 0%, #0b0f19 55%, #070a12 100%);
        color: #FFFFFF;
    }
    .glass-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(0, 255, 255, 0.22);
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.9rem;
        backdrop-filter: blur(10px);
        line-height: 1.6;
    }
    .cite-card {
        background: rgba(138, 43, 226, 0.08);
        border-left: 3px solid #00FFFF;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        background: rgba(0, 255, 255, 0.14);
        color: #00FFFF;
        border: 1px solid rgba(0, 255, 255, 0.35);
        margin-right: 0.4rem;
    }
    .quote-text {
        color: #E6EDF3;
        font-style: italic;
        margin-top: 0.45rem;
        line-height: 1.5;
    }
    h1, h2, h3 { color: #FFFFFF !important; }
    [data-testid="stMetricValue"] { color: #00FFFF !important; }
    [data-testid="stMetricLabel"] { color: #B8C4D0 !important; }
    .stButton > button {
        background: rgba(255, 255, 255, 0.08);
        color: #FFFFFF !important;
        border: 1px solid rgba(0, 255, 255, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar controls
with st.sidebar:
    st.title("Retrieval Controls")
    api_url = st.text_input("FastAPI URL", value="http://127.0.0.1:8000").rstrip("/")
    top_k = st.slider("Top-K Citations", min_value=1, max_value=10, value=3)
    use_reranker = st.toggle("Enable FlashRank Reranker", value=False)
    candidate_k = st.slider(
        "RRF Candidate Pool",
        min_value=5,
        max_value=30,
        value=10,
        disabled=not use_reranker,
    )

    st.divider()
    try:
        health_resp = requests.get(f"{api_url}/health", timeout=3)
        health_resp.raise_for_status()
        health = health_resp.json()
        st.success(f"API Online • {health.get('chunks_loaded', 0)} chunks indexed")
    except requests.RequestException:
        st.error("API Offline — start uvicorn in another terminal")

# Header
st.markdown("# Hybrid RAG <span style='color:#00FFFF;'>with Verified Citations</span>", unsafe_allow_html=True)
st.caption("BM25 + Qdrant Dense Vectors + Reciprocal Rank Fusion (k=60) + FlashRank Reranker + Verbatim Quote Gate")

# Quick sample buttons
if "query_input" not in st.session_state:
    st.session_state.query_input = ""

sample_queries = [
    "how to document extra response models in OpenAPI",
    "root_path behind nginx proxy",
    "AsyncClient ASGITransport pytest.mark.anyio",
]
cols = st.columns(len(sample_queries))
for col, sample in zip(cols, sample_queries):
    if col.button(sample, use_container_width=True):
        st.session_state.query_input = sample

query = st.text_input(
    "Ask a question over the FastAPI documentation",
    value=st.session_state.query_input,
    placeholder="e.g., How do I return a custom HTTP status code with JSONResponse?",
)

if st.button("Search & Verify", type="primary") and query.strip():
    with st.spinner("Running hybrid retrieval, reranking, and citation verification..."):
        try:
            resp = requests.post(
                f"{api_url}/query",
                json={
                    "query": query.strip(),
                    "top_k": top_k,
                    "use_reranker": use_reranker,
                    "candidate_k": candidate_k,
                },
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

    answer_mode = data.get("answer_mode", "unknown")

    # KPI strip
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Answer Mode", answer_mode.upper())
    m2.metric("Citation Pass Rate", f"{data.get('citation_pass_rate', 0) * 100:.0f}%")
    m3.metric("Rejected Quotes", data.get("rejected_citations", 0))
    m4.metric("Latency", f"{data.get('latency_ms', 0):.1f} ms")

    # Answer (escaped to prevent HTML/XSS injection)
    safe_answer = html.escape(data.get("answer", "")).replace("\n", "<br>")
    st.subheader("Answer")
    st.markdown(f"<div class='glass-card'>{safe_answer}</div>", unsafe_allow_html=True)

    # Verified citations
    citations = data.get("citations", [])
    st.subheader(f"Verified Citations ({len(citations)})")
    if answer_mode == "general_llm":
        st.info("Answered from general knowledge — query was outside the indexed FastAPI docs.")
    elif not citations:
        st.warning("No quotes passed verbatim verification against the retrieved chunks.")
    else:
        for i, cite in enumerate(citations, start=1):
            safe_doc = html.escape(cite.get("doc_id", ""))
            safe_title = html.escape(cite.get("title", ""))
            safe_section = html.escape(cite.get("section", ""))
            safe_quote = html.escape(cite.get("quote", ""))
            st.markdown(
                f"""
                <div class='cite-card'>
                    <span class='badge'>#{i}</span>
                    <span class='badge'>{safe_doc}</span>
                    <strong>{safe_title} &rsaquo; {safe_section}</strong>
                    <div class='quote-text'>"{safe_quote}"</div>
                </div>
                """,
                unsafe_allow_html=True,
            )