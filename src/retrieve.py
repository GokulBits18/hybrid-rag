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
    ) -> None:
        self.chunks = chunks
        self.model = model
        self.text_field = text_field
        self.ranker = ranker

        texts = [c[text_field] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def _bm25_ranks(self, query: str) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def _dense_ranks(self, query: str) -> list[tuple[int, float]]:
        q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = self.embeddings @ q_emb
        order = np.argsort(scores)[::-1]
        return [(int(i), float(scores[i])) for i in order]

    def _rrf_ranks(self, query: str, rrf_k: int = 60, pool_k: int = 50) -> list[tuple[int, float]]:
        bm25_ids = [idx for idx, _ in self._bm25_ranks(query)[:pool_k]]
        dense_ids = [idx for idx, _ in self._dense_ranks(query)[:pool_k]]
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
        if mode == "bm25":
            ranked = self._bm25_ranks(query)[:top_k]
        elif mode == "dense":
            ranked = self._dense_ranks(query)[:top_k]
        elif mode == "hybrid":
            ranked = self._rrf_ranks(query, rrf_k=rrf_k)[:top_k]
        elif mode == "hybrid_rerank":
            if self.ranker is None:
                raise ValueError("Pass a FlashRank Ranker to use mode='hybrid_rerank'.")
            candidates = self._rrf_ranks(query, rrf_k=rrf_k)[:candidate_k]
            if not candidates:
                return []
            passages = [
                {"id": idx, "text": self.chunks[idx][self.text_field]}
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