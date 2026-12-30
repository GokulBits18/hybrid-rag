import json
import re
from pathlib import Path
import numpy as np
from flashrank import Ranker, RerankRequest
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("data/chunks.json")


def tokenize(text: str) -> list[str]:
    # Preserve hyphens and underscores for flags, params, and error codes
    return re.findall(r"[a-z0-9_-]+", text.lower())


def load_chunks(path: Path = CHUNKS_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


class HybridRetriever:
    def __init__(
        self,
        chunks: list[dict],
        model: SentenceTransformer,
        text_field: str = "contextual_text",
        ranker: Ranker | None = None,
        qdrant_client=None,
        collection_name: str = "fastapi_docs",
    ) -> None:
        self.chunks = chunks
        self.chunk_idx_by_id = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        self.model = model
        self.text_field = text_field
        self.ranker = ranker
        self.qdrant_client = qdrant_client
        self.collection_name = collection_name

        texts = [c[text_field] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

        # Only compute in-memory embeddings if Qdrant isn't backing dense search
        self.embeddings = None
        if self.qdrant_client is None:
            self.embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

    def _bm25_ranks(self, query: str, pool_k: int = 50) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:pool_k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def _dense_ranks(self, query: str, pool_k: int = 50) -> list[tuple[int, float]]:
        q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        if self.qdrant_client is not None:
            hits = self.qdrant_client.query_points(
                collection_name=self.collection_name,
                query=q_emb.tolist(),
                limit=pool_k,
            ).points
            ranked: list[tuple[int, float]] = []
            for hit in hits:
                cid = hit.payload["chunk_id"]
                if cid in self.chunk_idx_by_id:
                    ranked.append((self.chunk_idx_by_id[cid], float(hit.score)))
            return ranked

        scores = self.embeddings @ q_emb
        order = np.argsort(scores)[::-1][:pool_k]
        return [(int(i), float(scores[i])) for i in order]

    def _rrf_ranks(self, query: str, rrf_k: int = 60, pool_k: int = 50) -> list[tuple[int, float]]:
        bm25_ids = [idx for idx, _ in self._bm25_ranks(query, pool_k=pool_k)]
        dense_ids = [idx for idx, _ in self._dense_ranks(query, pool_k=pool_k)]
        fused: dict[int, float] = {}
        for ids in (bm25_ids, dense_ids):
            for rank, doc_idx in enumerate(ids, start=1):
                fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (rrf_k + rank)
        return sorted(fused.items(), key=lambda x: x[1], reverse=True)

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        rrf_k: int = 60,
        candidate_k: int = 20,
    ) -> list[dict]:
        pool_k = max(50, candidate_k, top_k * 3)

        if mode == "bm25":
            ranked = self._bm25_ranks(query, pool_k=pool_k)[:top_k]
        elif mode == "dense":
            ranked = self._dense_ranks(query, pool_k=pool_k)[:top_k]
        elif mode == "hybrid":
            ranked = self._rrf_ranks(query, rrf_k=rrf_k, pool_k=pool_k)[:top_k]
        elif mode == "hybrid_rerank":
            if self.ranker is None:
                raise ValueError("Pass a FlashRank Ranker to use mode='hybrid_rerank'.")
            candidates = self._rrf_ranks(query, rrf_k=rrf_k, pool_k=pool_k)[:candidate_k]
            if not candidates:
                return []
            passages = [
                {"id": idx, "text": self.chunks[idx][self.text_field][:1200]}
                for idx, _ in candidates
            ]
            reranked = self.ranker.rerank(RerankRequest(query=query, passages=passages))
            ranked = [(int(item["id"]), float(item["score"])) for item in reranked[:top_k]]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        results = []
        for idx, score in ranked:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "section": chunk["section"],
                    "score": round(score, 4),
                    "raw_text": chunk["raw_text"],
                }
            )
        return results

    def score_relevance(self, query: str, hits: list[dict]) -> float:
        """Score top retrieved hits with FlashRank strictly for out-of-scope gating."""
        if not hits or self.ranker is None:
            return 1.0
        passages = [
            {"id": i, "text": self.chunks[self.chunk_idx_by_id[h["chunk_id"]]][self.text_field][:1200]}
            for i, h in enumerate(hits[:3])
            if h["chunk_id"] in self.chunk_idx_by_id
        ]
        if not passages:
            return 0.0
        scored = self.ranker.rerank(RerankRequest(query=query, passages=passages))
        return max((float(item["score"]) for item in scored), default=0.0)    