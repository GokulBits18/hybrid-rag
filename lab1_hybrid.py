import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DOCS = [
    ("doc-1", "Error code TS-999 occurs when the upstream TLS handshake fails due to an expired client certificate."),
    ("doc-2", "Error code AUTH-401 means the bearer token is missing, malformed, or revoked."),
    ("doc-3", "Error code DB-503 indicates the primary read replica is temporarily unreachable during failover."),
    ("doc-4", "If upstream calls hang indefinitely, lower the connection deadline or set a read timeout in gateway.yaml."),
    ("doc-5", "Rate limiting defaults to 100 requests per minute per API key using a sliding window."),
    ("doc-6", "Enable exponential backoff with jitter when retrying transient 5xx responses from downstream services."),
    ("doc-7", "List endpoints use cursor-based pagination; pass next_cursor from the previous response."),
    ("doc-8", "Configure the /healthz endpoint to verify database connectivity before marking a container ready."),
    ("doc-9", "Webhook payloads are signed with HMAC-SHA256 in the X-Signature header for verification."),
]


def tokenize(text: str) -> list[str]:
    # Keep hyphens intact so identifiers like "ts-999" stay a single token
    return re.findall(r"[a-z0-9-]+", text.lower())


# 1. Build BM25 index (keyword search)
tokenized_corpus = [tokenize(text) for _, text in DOCS]
bm25 = BM25Okapi(tokenized_corpus)

# 2. Build Dense vector index (semantic search)
# First run downloads ~90 MB for all-MiniLM-L6-v2
model = SentenceTransformer("all-MiniLM-L6-v2")
doc_texts = [text for _, text in DOCS]
doc_embs = model.encode(doc_texts, normalize_embeddings=True)


def search_bm25(query: str) -> list[tuple[int, float]]:
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(scores)[::-1]
    return [(int(i), float(scores[i])) for i in order]


def search_dense(query: str) -> list[tuple[int, float]]:
    q_emb = model.encode([query], normalize_embeddings=True)[0]
    scores = doc_embs @ q_emb  # Cosine similarity because vectors are normalized
    order = np.argsort(scores)[::-1]
    return [(int(i), float(scores[i])) for i in order]


def rrf_fuse(ranked_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, doc_idx in enumerate(ranked, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


def run_query(query: str, top_k: int = 3) -> None:
    bm25_res = search_bm25(query)
    dense_res = search_dense(query)

    # Only pass positive BM25 matches into RRF so zero-score docs don't add noise
    bm25_ids = [idx for idx, score in bm25_res if score > 0]
    dense_ids = [idx for idx, _ in dense_res]
    rrf_res = rrf_fuse([bm25_ids, dense_ids], k=60)

    print(f"\n{'=' * 72}")
    print(f"QUERY: {query!r}")
    print(f"{'=' * 72}")

    for label, results in [("BM25 (keyword)", bm25_res), ("Dense (semantic)", dense_res), ("RRF (hybrid k=60)", rrf_res)]:
        print(f"\n  {label}:")
        for rank, (idx, score) in enumerate(results[:top_k], start=1):
            doc_id, text = DOCS[idx]
            print(f"    {rank}. [{doc_id}] (score={score:.4f}) {text[:68]}...")


if __name__ == "__main__":
    run_query("TS-999")
    run_query("request taking too long")