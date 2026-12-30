# Hybrid RAG with Verified Citations & Eval Benchmark

A measurable Retrieval-Augmented Generation (RAG) service built over public FastAPI documentation. It pairs **BM25 keyword search**, **Qdrant dense vector search**, **Reciprocal Rank Fusion (RRF)**, a **data-calibrated FlashRank relevance gate**, and a **deterministic verbatim citation verifier**—served via **FastAPI**, **Streamlit**, and **Docker**.

<!-- Drop a screenshot of your Streamlit UI at docs/streamlit_ui.png -->
[docs/streamlit_ui.png]

## Architecture

```text
Public Markdown Docs (38 FastAPI files -> 37 non-empty docs after 15-word filter)
  │
  ▼  src/ingest.py (160-word overlapping chunks + structural contextual prefix)
295 Chunks (raw_text + contextual_text + optional llm_contextual_text)
  │
  ├──► BM25Okapi (exact tokens: preserves hyphens & underscores)
  └──► Qdrant Dense Vectors (all-MiniLM-L6-v2, 384-dim cosine, UUID5 IDs)
         │
         ▼  src/retrieve.py — shared by both eval.py and src/api.py
   Reciprocal Rank Fusion (k=60)
         │
         ▼  FlashRank Relevance Gate (threshold = 0.05, calibrated via F1 = 1.000)
    ├── In-Scope     ──► LLM (JSON mode via httpx + retries) ──► src/verify.py (verbatim quote gate)
    └── Out-of-Scope ──► Direct LLM response (0 fake citations)
```

## Retrieval Benchmark (`eval.py`)

Evaluated on **62 questions** (`data/eval_set.json`: **40 in-scope** chunk/section-level queries across all 37 docs—20 paraphrased + 20 exact-identifier—plus **22 out-of-scope** queries, including 10 hard Starlette, Pydantic v2, Flask, SQLAlchemy, and Uvicorn near-misses). Run on laptop CPU using `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-12-v2`:

| Pipeline Variant | Doc R@5 | Section R@5 | Chunk R@5 | Chunk MRR@5 | Median Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 (plain) | 92.5% | 87.5% | 87.5% | 0.728 | 2.5 ms |
| Dense (plain) | 90.0% | 77.5% | 77.5% | 0.627 | 18.0 ms |
| Hybrid RRF (`k=60`, plain) | 92.5% | 87.5% | 87.5% | 0.729 | 21.0 ms |
| **Hybrid RRF (`k=60`, structural prefix)** | **95.0%** | **92.5%** | **92.5%** | **0.817** | **20.7 ms** |
| Hybrid RRF + FlashRank Reranker (structural) | 95.0% | 87.5% | 87.5% | 0.713 | 2197.9 ms |
| Hybrid RRF (`k=60`, 3B LLM contextual) | 95.0% | 87.5% | 87.5% | 0.699 | 18.8 ms |
| Hybrid RRF + FlashRank Reranker (LLM contextual) | 92.5% | 70.0% | 70.0% | 0.460 | 2263.9 ms |

### Key Empirical Findings
- **Controlled reranker comparison:** Holding the text representation fixed at `structural prefix`, `Hybrid RRF` (**92.5% Chunk R@5, 0.817 MRR, 20.7 ms**) still outperforms `Hybrid RRF + Reranker (structural)` (**87.5% Chunk R@5, 0.713 MRR, 2197.9 ms**). Because `ms-marco-MiniLM-L-12-v2` is trained on web search rather than Python API docs, the API defaults to `Hybrid RRF (structural prefix)` for ranking and uses FlashRank strictly as a fast top-3 relevance gate (`score_relevance()`).
- **Structural prefix beat 3B LLM summaries:** Adding a zero-cost `Page | Section | Source` prefix lifted Chunk R@5 from **87.5% -> 92.5%** and Chunk MRR@5 from **0.729 -> 0.817**. Generating per-chunk summaries with a 3B model (`llama3.2:latest`) produced repetitive sibling summaries on long pages (`oauth2-scopes.md`, `settings.md`) and pushed chunks toward `all-MiniLM-L6-v2`'s 256-token ceiling, dropping Chunk MRR@5 to `0.699`.

## Relevance Gate Calibration (Held-Out 60/40 Split)

FlashRank max top-3 scores (`score_relevance()`) were split deterministically (`seed=42`) into **60% calibration (n=37)** and **40% held-out test (n=25)** across all **40 in-scope** and **22 out-of-scope** queries (including 10 hard Starlette/Pydantic/Flask/Uvicorn near-misses):

- **In-scope (n=40):** min `0.071`, median `0.998`, max `1.000`
- **Out-of-scope + hard near-misses (n=22):** min `0.000`, median `0.000`, max `0.674`
- **Calibrated threshold (60% train):** **`0.70`** (`Train F1 = 1.000`)
- **Held-out unseen test (40% test, n=25):** **`F1 = 0.968`**, **`Precision = 1.000`**, **`Recall = 0.938`**

[docs/threshold_distribution.png]

## End-to-End Citation & Faithfulness Results

Measured via `python eval.py --with-llm --llm-sample 10` on a **seeded random sample (`n=10`, `seed=42`)** using full chunk `raw_text` (no truncation), `openai/gpt-oss-20b` (Groq), and `src/verify.py` (JSON parse failures counted as `0.0` in the denominator):

| Metric | Result (`n=10`) | Notes |
| :--- | :---: | :--- |
| **JSON Parse Failures** | **0 / 10** | Counted as `0.0` in both metrics below if any occur |
| **Verbatim Citation Pass Rate** | **86.7%** | Up from `76.7%` when chunks were truncated to 500 chars |
| **Answer Faithfulness Rate** | **70.0%** | Up from `60.0%` when chunks were truncated to 500 chars |

> **Methodology caveat:** Both the generator and faithfulness judge used `openai/gpt-oss-20b` (same-model judging can introduce self-preference bias), and `n=10` carries a wide confidence interval. Evaluating with an independent judge model over `n=30+` queries is the next planned step.

## Design Questions Answered

- **How do I know retrieval got better, in numbers?**
  `eval.py` benchmarks the exact same `HybridRetriever` class shipped in `src/api.py` on **Doc/Section/Chunk R@5**, **Chunk MRR@5**, and **median latency** across 52 queries, plus citation pass rate and faithfulness.
- **What happens for an exact code or name in the query?**
  The BM25 tokenizer (`[a-z0-9_-]+`) keeps hyphens and underscores intact so identifiers like `TS-999`, `root_path`, or `HTTP_201_CREATED` stay single tokens. RRF (`k=60`) merges BM25 and cosine similarity purely by rank position without comparing incompatible score scales.
- **How do I prove each cited quote is real?**
  Every citation passes through `verify_citations()` in `src/verify.py`. A quote is returned only if its `chunk_id` was retrieved for that query and the whitespace-normalized quote appears **verbatim** inside `chunk["raw_text"]`.

## How to Run the Evaluation

`data/eval_set.json` was generated from `data/chunks.json` via `scripts/build_eval_set.py` (round-robin across all 37 docs, alternating paraphrased and exact-identifier questions, plus 12 hand-written out-of-scope queries).

```powershell
# Re-run the 52-question retrieval benchmark + regenerate docs/threshold_distribution.png
python eval.py

# Also measure Verbatim Citation Pass Rate and Faithfulness (requires Ollama or Groq env vars)
python eval.py --with-llm --llm-sample 10

# Optional: regenerate the 52-question eval set or LLM contextual summaries
python -m scripts.build_eval_set
python -m scripts.add_llm_context
```

## Project Structure

```text
hybrid-rag/
├── app.py                        # Streamlit frontend (HTML-escaped, live retrieval controls)
├── eval.py                       # 52-question retrieval + threshold + faithfulness benchmark
├── lab1_hybrid.py                # Minimal BM25 + Dense + RRF teaching script
├── scripts/
│   ├── build_eval_set.py         # Generates 52 chunk/section-level + out-of-scope queries
│   └── add_llm_context.py        # Resumable batch generator for LLM contextual summaries
├── src/
│   ├── ingest.py                 # Heading-aware overlapping chunker + structural prefix
│   ├── retrieve.py               # Unified HybridRetriever (BM25, Qdrant/in-memory Dense, RRF, FlashRank)
│   ├── index_qdrant.py           # Idempotent Qdrant indexer with deterministic UUID5 IDs
│   ├── verify.py                 # Deterministic verbatim citation verifier
│   └── api.py                    # FastAPI service (/health, /query) using httpx + retries
├── data/
│   ├── chunks.json               # 295 chunked FastAPI docs (raw, structural, LLM contextual)
│   └── eval_set.json             # 52 evaluation queries (40 in-scope + 12 out-of-scope)
├── docs/
│   ├── threshold_distribution.png
│   └── streamlit_ui.png
├── Dockerfile
├── docker-compose.yml            # Pinned qdrant/qdrant:v1.13.4 + FastAPI service
└── requirements.txt
```

## Quickstart

### Option 1: Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install streamlit requests matplotlib

# 1. Index chunks into local Qdrant (skips automatically if already synced; use --force to rebuild)
python -m src.index_qdrant

# 2. Start FastAPI (works offline in extractive mode, or set Ollama/Groq env vars)
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL    = "llama3.2:latest"
uvicorn src.api:app --reload
```

In a second terminal, launch Streamlit:

```powershell
streamlit run app.py
```

- **Streamlit UI:** `http://localhost:8501`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

### Option 2: Run with Docker Compose

```bash
docker compose up --build
```

Starts Qdrant (`v1.13.4`) on port `6333`, indexes `data/chunks.json` idempotently, and exposes FastAPI on port `8000`.

### Example API Request

```powershell
$body = @{ query = "how to document extra response models in OpenAPI"; top_k = 3 } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/query" -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

### Reproducing the Raw Docs

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/fastapi/fastapi.git temp_fastapi
git -C temp_fastapi sparse-checkout set docs/en/docs
```

## Limitations & Next Steps

- **Synthetic eval set bias:** The 40 in-scope questions were LLM-generated from the chunks themselves; replacing a subset with real user/StackOverflow FastAPI questions would make the benchmark harder and less correlated with chunk phrasing.
- **End-to-end LLM sample size (`n=10`):** Generation metrics were bounded by Groq's 8,000 TPM free tier; scaling to `n=30+` and testing stricter grounding prompts should improve faithfulness above 60%.
- **3B contextual summaries & 256-token embedding ceiling:** Re-testing Anthropic-style contextual prefixes with a stronger summarizer (e.g., 70B+ model) and a longer-context embedding model (e.g., `bge-small-en-v1.5` or `nomic-embed-text`) is the logical next experiment.
- **Domain-matched reranker:** Replacing web-trained `ms-marco-MiniLM-L-12-v2` with a code/technical-doc cross-encoder or skipping reranking in favor of `Hybrid RRF (structural prefix)` avoids the 2.3s CPU latency penalty.