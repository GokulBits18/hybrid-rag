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

Evaluated on **52 questions** (`data/eval_set.json`: **40 in-scope** chunk/section-level queries across all 37 docs—20 paraphrased + 20 exact-identifier—plus **12 out-of-scope** queries including Django/Flask near-misses). Run on laptop CPU using `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-12-v2`:

| Pipeline Variant | Doc R@5 | Section R@5 | Chunk R@5 | Chunk MRR@5 | Median Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 (plain) | 92.5% | 87.5% | 87.5% | 0.728 | 3.0 ms |
| Dense (plain) | 90.0% | 77.5% | 77.5% | 0.627 | 21.7 ms |
| Hybrid RRF (`k=60`, plain) | 92.5% | 87.5% | 87.5% | 0.729 | 25.7 ms |
| **Hybrid RRF (`k=60`, structural prefix)** | **95.0%** | **92.5%** | **92.5%** | **0.817** | **25.1 ms** |
| Hybrid RRF (`k=60`, 3B LLM contextual) | 95.0% | 87.5% | 87.5% | 0.699 | 25.9 ms |
| Hybrid RRF + FlashRank Reranker (LLM contextual) | 92.5% | 70.0% | 70.0% | 0.460 | 2338.0 ms |

### Key Empirical Findings
- **Structural prefix beat 3B LLM summaries:** Adding a zero-cost `Page | Section | Source` prefix lifted Chunk R@5 from **87.5% -> 92.5%** and Chunk MRR@5 from **0.729 -> 0.817** at ~25 ms. Generating per-chunk summaries with a 3B model (`llama3.2:latest`) produced repetitive sibling summaries on long pages (`oauth2-scopes.md`, `settings.md`) and pushed chunks toward `all-MiniLM-L6-v2`'s 256-token ceiling, dropping Chunk MRR@5 to `0.699`.
- **MS-MARCO reranking hurt chunk ranking on technical docs:** `ms-marco-MiniLM-L-12-v2` (trained on web search, not Python API docs) reduced Chunk MRR@5 while adding ~90x CPU latency (`25.1 ms -> 2338.0 ms`). Keeping `Hybrid RRF (structural prefix)` as the primary ranker and using FlashRank strictly where it wins (relevance gating) gave the best speed/accuracy trade-off.

## Relevance Gate Calibration

Rather than picking a magic threshold, FlashRank top-1 scores were plotted across all **40 in-scope** vs. **12 out-of-scope** queries:

- **In-scope (n=40):** min `0.065`, median `0.998`, max `1.000`
- **Out-of-scope (n=12):** min `0.000`, median `0.000`, max `0.011`
- **Chosen threshold:** **`0.05`** (`F1 = 1.000`, `Precision = 1.000`, `Recall = 1.000`)

[docs/threshold_distribution.png]

## End-to-End Citation & Faithfulness Results

Measured via `python eval.py --with-llm --llm-sample 10` using `openai/gpt-oss-20b` (Groq) with `src/verify.py` and an LLM-as-judge faithfulness check:

| Metric | Result (`n=10`) | What it measures |
| :--- | :---: | :--- |
| **Verbatim Citation Pass Rate** | **76.7%** | Share of LLM-generated quotes found word-for-word in the retrieved `raw_text` (23.3% altered/paraphrased quotes were caught and blocked before reaching the user) |
| **Answer Faithfulness Rate** | **60.0%** | Share of answers where a strict LLM judge verified every factual claim against the retrieved context |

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
Invoke-RestMethod -Uri "[http://127.0.0.1:8000/query](http://127.0.0.1:8000/query)" -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

### Reproducing the Raw Docs

```powershell
git clone --depth 1 --filter=blob:none --sparse [https://github.com/fastapi/fastapi.git](https://github.com/fastapi/fastapi.git) temp_fastapi
git -C temp_fastapi sparse-checkout set docs/en/docs
```

## Limitations & Next Steps

- **Synthetic eval set bias:** The 40 in-scope questions were LLM-generated from the chunks themselves; replacing a subset with real user/StackOverflow FastAPI questions would make the benchmark harder and less correlated with chunk phrasing.
- **End-to-end LLM sample size (`n=10`):** Generation metrics were bounded by Groq's 8,000 TPM free tier; scaling to `n=30+` and testing stricter grounding prompts should improve faithfulness above 60%.
- **3B contextual summaries & 256-token embedding ceiling:** Re-testing Anthropic-style contextual prefixes with a stronger summarizer (e.g., 70B+ model) and a longer-context embedding model (e.g., `bge-small-en-v1.5` or `nomic-embed-text`) is the logical next experiment.
- **Domain-matched reranker:** Replacing web-trained `ms-marco-MiniLM-L-12-v2` with a code/technical-doc cross-encoder or skipping reranking in favor of `Hybrid RRF (structural prefix)` avoids the 2.3s CPU latency penalty.