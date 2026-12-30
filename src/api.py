import json
import os
import re
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from flashrank import Ranker
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from src.index_qdrant import COLLECTION_NAME, get_qdrant_client
from src.retrieve import HybridRetriever, load_chunks
from src.verify import verify_citations

RELEVANCE_THRESHOLD = 0.70
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    chunks = load_chunks()
    qdrant = get_qdrant_client()
    model = SentenceTransformer("all-MiniLM-L6-v2")

    cache_dir = os.getenv("FLASHRANK_CACHE_DIR")
    ranker = (
        Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=cache_dir)
        if cache_dir
        else Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    )

    state["chunks"] = chunks
    state["chunk_by_id"] = {c["chunk_id"]: c for c in chunks}
    state["qdrant"] = qdrant
    state["http"] = httpx.Client(timeout=httpx.Timeout(90.0, connect=5.0))
    state["retriever"] = HybridRetriever(
        chunks=chunks,
        model=model,
        text_field="contextual_text",
        ranker=ranker,
        qdrant_client=qdrant,
        collection_name=COLLECTION_NAME,
    )
    yield
    state["http"].close()
    state["qdrant"].close()


app = FastAPI(title="Hybrid RAG API", version="1.0.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=3, ge=1, le=10)
    use_reranker: bool = False  # Default to winning Hybrid RRF (structural prefix)
    candidate_k: int = Field(default=10, ge=5, le=50)


def build_extractive_answer(retrieved: list[dict]) -> tuple[str, list[dict]]:
    if not retrieved:
        return "No relevant documentation found.", []

    top = retrieved[0]
    raw_citations = []
    for chunk in retrieved:
        snippet = chunk["raw_text"].strip()
        quote = snippet[:180].rsplit(" ", 1)[0] if len(snippet) > 180 else snippet
        raw_citations.append(
            {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "section": chunk["section"],
                "quote": quote,
            }
        )

    answer = f"From {top['title']} ({top['section']}): {top['raw_text'][:350].strip()}..."
    return answer, raw_citations


def _call_llm(messages: list[dict], json_mode: bool = False, retries: int = 2) -> str:
    base_url = os.getenv("LLM_BASE_URL", "").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "ollama")
    model = os.getenv("LLM_MODEL", "llama3.2:latest")
    if not base_url:
        raise ValueError("LLM_BASE_URL not set")

    payload: dict = {"model": model, "temperature": 0.2, "max_tokens": 1024, "messages": messages}
    if json_mode:
        payload["temperature"] = 0.0

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = state["http"].post(
                f"{base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {api_key}"},
            )
            resp.raise_for_status()
            return (resp.json()["choices"][0]["message"]["content"] or "").strip()
        except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                raise
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))

    raise last_exc  # type: ignore[misc]


def generate_llm_answer(query: str, retrieved: list[dict], relevance_score: float) -> tuple[str, list[dict], str]:
    is_doc_relevant = bool(retrieved) and relevance_score >= RELEVANCE_THRESHOLD

    if not is_doc_relevant:
        try:
            answer = _call_llm(
                [
                    {"role": "system", "content": "You are a helpful assistant. Answer concisely and clearly."},
                    {"role": "user", "content": query},
                ],
                json_mode=False,
            )
            return answer, [], "general_llm"
        except (ValueError, httpx.HTTPError, KeyError):
            return (
                "This question isn't covered in the indexed FastAPI docs, and no LLM is configured for general answers.",
                [],
                "out_of_scope",
            )

    # Pass full raw_text of each chunk (no [:500] truncation)
    context = "\n\n".join(
        f"[{c['chunk_id']}] ({c['title']} > {c['section']}):\n{c['raw_text']}"
        for c in retrieved
    )
    system_prompt = (
        "Answer the user's question using ONLY the provided FastAPI documentation chunks. "
        "Output ONLY raw JSON (no markdown) with keys 'answer' (concise 2-4 sentences) and 'citations' "
        "([{\"chunk_id\": \"...\", \"quote\": \"...\"}]). "
        "Every 'quote' MUST be copied word-for-word from that exact chunk_id."
    )
    try:
        raw = _call_llm(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Question: {query}\n\nChunks:\n{context}"},
            ],
            json_mode=True,
        )
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise json.JSONDecodeError("No JSON object found", raw, 0)
        parsed = json.loads(match.group(0))

        raw_citations = []
        for item in parsed.get("citations", []):
            cid = item.get("chunk_id", "")
            chunk = state["chunk_by_id"].get(cid, {})
            raw_citations.append(
                {
                    "chunk_id": cid,
                    "doc_id": chunk.get("doc_id", ""),
                    "title": chunk.get("title", ""),
                    "section": chunk.get("section", ""),
                    "quote": item.get("quote", ""),
                }
            )
        return parsed.get("answer", "").strip(), raw_citations, "rag_llm"
    except (ValueError, httpx.HTTPError, KeyError, json.JSONDecodeError):
        answer, cites = build_extractive_answer(retrieved)
        return answer, cites, "extractive_fallback"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_loaded": len(state.get("chunks", []))}


@app.post("/query")
def query_docs(req: QueryRequest) -> dict:
    t0 = time.perf_counter()
    mode = "hybrid_rerank" if req.use_reranker else "hybrid"
    retrieved = state["retriever"].search(
        req.query,
        mode=mode,
        top_k=req.top_k,
        candidate_k=req.candidate_k,
    )
    relevance_score = (
        retrieved[0]["score"]
        if (req.use_reranker and retrieved)
        else state["retriever"].score_relevance(req.query, retrieved)
    )
    answer, raw_citations, answer_mode = generate_llm_answer(req.query, retrieved, relevance_score)
    check = verify_citations(raw_citations, retrieved)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "query": req.query,
        "answer": answer,
        "answer_mode": answer_mode,
        "relevance_score": round(relevance_score, 4),
        "citations": check["verified"],
        "citation_pass_rate": check["pass_rate"],
        "rejected_citations": len(check["rejected"]),
        "latency_ms": latency_ms,
    }