# Hybrid RAG with Verified Citations & Eval Benchmark

A production-style Retrieval-Augmented Generation (RAG) service built over public FastAPI documentation. It combines **BM25 keyword search**, **Qdrant dense vector search**, **Reciprocal Rank Fusion (RRF)**, **FlashRank cross-encoder reranking**, a **relevance gate**, and a **deterministic verbatim citation verifier**—served via **FastAPI**, **Streamlit**, and **Docker**.

## Architecture

```text
Public Markdown Docs (38 FastAPI files)
  │
  ▼  src/ingest.py (160-word overlapping chunks + structural contextual prefix)
295 Chunks (raw_text + contextual_text)
  │
  ├──► BM25Okapi (exact tokens: preserves hyphens & underscores)
  └──► Qdrant Dense Vectors (all-MiniLM-L6-v2, 384-dim cosine)
         │
         ▼  Reciprocal Rank Fusion (k=60)
   Top 10–20 Candidates
         │
         ▼  FlashRank Cross-Encoder Reranker (ms-marco-MiniLM-L-12-v2)
   Relevance Gate (score >= 0.25)
    ├── Relevant  ──► Ollama LLM (JSON mode) ──► src/verify.py (verbatim quote check)
    └── General   ──► Direct LLM response (0 fake citations)
```

## Evaluation Benchmark (`eval.py`)

Measured on **295 chunks across 37 FastAPI documentation files** using a mixed conceptual + exact-identifier evaluation set (`data/eval_set.json`, `all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-12-v2` on laptop CPU):

| Pipeline Variant | Recall@5 | MRR@5 | Median Latency (CPU) |
| :--- | :---: | :---: | :---: |
| BM25 (plain) | 90.00% | 0.900 | 1.3 ms |
| Dense (plain) | 100.00% | 0.900 | 22.9 ms |
| Hybrid RRF (`k=60`, plain) | 90.00% | 0.900 | 18.6 ms |
| Hybrid RRF (`k=60`, contextual prefix) | 90.00% | 0.900 | 17.8 ms |
| **Hybrid RRF + FlashRank Reranker (contextual)** | **100.00%** | **1.000** | **2573.8 ms** |

**Key takeaway:** On `"how to document extra response models in OpenAPI"`, BM25 matched generic terms (`response`, `OpenAPI`) in unrelated pages and pushed `advanced/additional-responses.md` just outside the top 5. Rescoring the top 20 RRF candidates with FlashRank lifted Recall@5 from **90% to 100%** and MRR@5 from **0.900 to 1.000** (every expected doc ranked #1). Reducing `candidate_k` from `20` to `10` in the API cuts CPU reranking latency roughly in half (~1.19 s) while keeping the top hit at #1.

## Design Questions Answered

- **How do I know retrieval got better, in numbers?**
  Every retrieval change is benchmarked in `eval.py` on **Recall@5**, **MRR@5**, and **median latency** across all 5 variants so accuracy gains are weighed directly against latency cost.
- **What happens for an exact code or name in the query?**
  The BM25 tokenizer (`[a-z0-9_-]+`) keeps hyphens and underscores intact so identifiers like `TS-999`, `root_path`, or `HTTP_201_CREATED` stay single tokens. RRF (`k=60`) merges BM25 and cosine similarity purely by rank position without comparing incompatible raw score scales.
- **How do I prove each cited quote is real?**
  Every citation passes through `verify_citations()` in `src/verify.py` before reaching the user. A quote is accepted only if its `chunk_id` was retrieved for that query and the whitespace-normalized quote appears **verbatim** in `chunk["raw_text"]`. Rejected quotes are dropped and tracked via `citation_pass_rate` and `rejected_citations`.

## Project Structure

```text
hybrid-rag/
├── app.py                 # Streamlit frontend with live retrieval controls
├── eval.py                # 5-variant retrieval benchmark (Recall@5, MRR@5, latency)
├── lab1_hybrid.py         # Minimal BM25 + Dense + RRF teaching script
├── src/
│   ├── ingest.py          # Heading-aware overlapping chunker + structural prefix
│   ├── retrieve.py        # Hybrid retriever (BM25, Dense, RRF, FlashRank)
│   ├── index_qdrant.py    # Indexes chunks into Qdrant (Docker or local disk)
│   ├── verify.py          # Deterministic verbatim citation verifier
│   └── api.py             # FastAPI service (/health, /query) + relevance gate
├── data/
│   ├── chunks.json        # 295 chunked FastAPI docs
│   └── eval_set.json      # Conceptual + exact-match evaluation queries
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Quickstart

### Option 1: Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install streamlit requests

# 1. Index chunks into local Qdrant
python -m src.index_qdrant

# 2. Start FastAPI (optional: set Ollama or Groq env vars for LLM answers)
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL    = "llama3.2:latest"
uvicorn src.api:app --reload
```

In a second terminal, launch the Streamlit UI:

```powershell
streamlit run app.py
```

- **Streamlit UI:** `http://localhost:8501`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

### Option 2: Run with Docker Compose

```bash
docker compose up --build
```

Starts Qdrant on port `6333`, indexes `data/chunks.json` automatically, and exposes FastAPI on port `8000`.

## Example API Request

```powershell
$body = @{ query = "how to document extra response models in OpenAPI"; top_k = 3 } | ConvertTo-Json
Invoke-RestMethod -Uri "[http://127.0.0.1:8000/query](http://127.0.0.1:8000/query)" -Method Post -ContentType "application/json" -Body $body
```

## Reproducing the Raw Docs (Optional)

```powershell
git clone --depth 1 --filter=blob:none --sparse [https://github.com/fastapi/fastapi.git](https://github.com/fastapi/fastapi.git) temp_fastapi
git -C temp_fastapi sparse-checkout set docs/en/docs
```