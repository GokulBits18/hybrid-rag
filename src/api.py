import json
import os
import re
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager

from fastapi import FastAPI
from flashrank import Ranker, RerankRequest
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.index_qdrant import COLLECTION_NAME, get_qdrant_client
from src.retrieve import load_chunks, tokenize
from src.verify import verify_citations

RELEVANCE_THRESHOLD = 0.25  # FlashRank score (0 to 1); below this = general question
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    chunks = load_chunks()
    state["chunks"] = chunks
    state["chunk_by_id"] = {c["chunk_id"]: c for c in chunks}
    state["bm25"] = BM25Okapi([tokenize(c["contextual_text"]) for c in chunks])
    state["model"] = SentenceTransformer("all-MiniLM-L6-v2")
    state["ranker"] = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    state["qdrant"] = get_qdrant_client()
    yield
    state["qdrant"].close()


app = FastAPI(title="Hybrid RAG API", version="1.0.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=3, ge=1, le=10)
    use_reranker: bool = True
    candidate_k: int = Field(default=10, ge=5, le=50)


def retrieve_hybrid(query: str, top_k: int, use_reranker: bool, candidate_k: int) -> list[dict]:
    chunks = state["chunks"]
    pool_k = max(candidate_k, top_k * 3)

    # 1. BM25 keyword ranks
    bm25_scores = state["bm25"].get_scores(tokenize(query))
    bm25_ids = [
        chunks[i]["chunk_id"]
        for i in sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)[:pool_k]
        if bm25_scores[i] > 0
    ]

    # 2. Qdrant dense vector ranks
    q_vec = state["model"].encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
    qdrant_hits = state["qdrant"].query_points(
        collection_name=COLLECTION_NAME,
        query=q_vec,
        limit=pool_k,
    ).points
    dense_ids = [hit.payload["chunk_id"] for hit in qdrant_hits]

    # 3. Reciprocal Rank Fusion (k=60)
    fused: dict[str, float] = {}
    for id_list in (bm25_ids, dense_ids):
        for rank, cid in enumerate(id_list, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank)

    rrf_sorted = sorted(fused.items(), key=lambda x: x[1], reverse=True)

    # 4. Optional cross-encoder reranking
    if use_reranker and rrf_sorted:
        candidates = rrf_sorted[:candidate_k]
        passages = [
            {"id": cid, "text": state["chunk_by_id"][cid]["contextual_text"]}
            for cid, _ in candidates
        ]
        reranked = state["ranker"].rerank(RerankRequest(query=query, passages=passages))
        final_pairs = [(item["id"], float(item["score"])) for item in reranked[:top_k]]
    else:
        final_pairs = rrf_sorted[:top_k]

    return [
        {**state["chunk_by_id"][cid], "score": round(score, 4)}
        for cid, score in final_pairs
    ]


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


def _call_ollama(messages: list[dict], json_mode: bool = False) -> str:
    base_url = os.getenv("LLM_BASE_URL", "").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "ollama")
    model = os.getenv("LLM_MODEL", "llama3.2:latest")
    if not base_url:
        raise ValueError("LLM_BASE_URL not set")

    payload: dict = {"model": model, "temperature": 0.2, "messages": messages}
    if json_mode:
        payload["temperature"] = 0.0
        payload["response_format"] = {"type": "json_object"}

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def generate_llm_answer(query: str, retrieved: list[dict], use_reranker: bool) -> tuple[str, list[dict], str]:
    top_score = retrieved[0]["score"] if retrieved else 0.0
    is_doc_relevant = bool(retrieved) and (not use_reranker or top_score >= RELEVANCE_THRESHOLD)

    # Branch 1: General question not in indexed docs -> normal LLM chat
    if not is_doc_relevant:
        try:
            answer = _call_ollama(
                [
                    {"role": "system", "content": "You are a helpful assistant. Answer concisely and clearly."},
                    {"role": "user", "content": query},
                ],
                json_mode=False,
            )
            return answer, [], "general_llm"
        except (ValueError, urllib.error.URLError, TimeoutError, KeyError):
            return (
                "This question isn't covered in the indexed FastAPI docs, and no LLM is configured for general answers.",
                [],
                "out_of_scope",
            )

    # Branch 2: Relevant to docs -> grounded RAG with verbatim citations
    context = "\n\n".join(
        f"[{c['chunk_id']}] ({c['title']} > {c['section']}):\n{c['raw_text']}"
        for c in retrieved
    )
    system_prompt = (
        "Answer the user's question using ONLY the provided FastAPI documentation chunks. "
        "Return strict JSON with keys 'answer' (concise 2-4 sentences) and 'citations' "
        "(a list of objects with 'chunk_id' and 'quote'). "
        "Every 'quote' MUST be copied word-for-word from that exact chunk_id."
    )
    try:
        raw = _call_ollama(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Question: {query}\n\nChunks:\n{context}"},
            ],
            json_mode=True,
        )
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
        parsed = json.loads(raw)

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
    except (ValueError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError):
        answer, cites = build_extractive_answer(retrieved)
        return answer, cites, "extractive_fallback"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_loaded": len(state.get("chunks", []))}


@app.post("/query")
def query_docs(req: QueryRequest) -> dict:
    t0 = time.perf_counter()
    retrieved = retrieve_hybrid(req.query, req.top_k, req.use_reranker, req.candidate_k)
    answer, raw_citations, answer_mode = generate_llm_answer(req.query, retrieved, req.use_reranker)
    check = verify_citations(raw_citations, retrieved)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "query": req.query,
        "answer": answer,
        "answer_mode": answer_mode,
        "citations": check["verified"],
        "citation_pass_rate": check["pass_rate"],
        "rejected_citations": len(check["rejected"]),
        "latency_ms": latency_ms,
    }