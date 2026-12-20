import json
import statistics
import time
from pathlib import Path
from flashrank import Ranker
from sentence_transformers import SentenceTransformer
from src.retrieve import HybridRetriever, load_chunks

EVAL_FILE = Path("data/eval_set.json")


def load_eval(available_docs: set[str]) -> list[dict]:
    items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    return [q for q in items if q["expected_doc"] in available_docs]


def evaluate(retriever: HybridRetriever, eval_set: list[dict], mode: str, top_k: int = 5) -> dict:
    hits, rr_scores, latencies_ms, misses = [], [], [], []

    for item in eval_set:
        t0 = time.perf_counter()
        results = retriever.search(item["query"], mode=mode, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        returned_docs = [r["doc_id"] for r in results]
        expected = item["expected_doc"]

        if expected in returned_docs:
            rank = returned_docs.index(expected) + 1
            hits.append(1.0)
            rr_scores.append(1.0 / rank)
        else:
            hits.append(0.0)
            rr_scores.append(0.0)
            misses.append((item["query"], expected, returned_docs[:2]))

    return {
        "recall_at_5": sum(hits) / len(hits),
        "mrr_at_5": sum(rr_scores) / len(rr_scores),
        "median_ms": statistics.median(latencies_ms),
        "misses": misses,
    }


def main() -> None:
    chunks = load_chunks()
    available_docs = {c["doc_id"] for c in chunks}
    eval_set = load_eval(available_docs)

    print(f"Loaded {len(chunks)} chunks across {len(available_docs)} docs.")
    print(f"Evaluating on {len(eval_set)} questions...\n")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")

    plain_ret = HybridRetriever(chunks, model=model, text_field="raw_text")
    ctx_ret = HybridRetriever(chunks, model=model, text_field="contextual_text", ranker=ranker)

    configs = [
        ("BM25 (plain)", plain_ret, "bm25"),
        ("Dense (plain)", plain_ret, "dense"),
        ("Hybrid RRF (plain)", plain_ret, "hybrid"),
        ("Hybrid RRF (contextual)", ctx_ret, "hybrid"),
        ("Hybrid RRF + Reranker (contextual)", ctx_ret, "hybrid_rerank"),
    ]

    print("| Pipeline Variant | Recall@5 | MRR@5 | Median Latency |")
    print("| :--- | :---: | :---: | :---: |")

    last_misses = []
    for name, ret, mode in configs:
        m = evaluate(ret, eval_set, mode=mode, top_k=5)
        print(f"| {name} | {m['recall_at_5']:.2%} | {m['mrr_at_5']:.3f} | {m['median_ms']:.1f} ms |")
        last_misses = m["misses"]

    if last_misses:
        print("\nMisses in Hybrid RRF + Reranker:")
        for q, expected, got in last_misses:
            print(f"  - Query: {q!r}\n    Expected: {expected} | Got top 2: {got}")
    else:
        print("\n0 misses with Hybrid RRF + Reranker!")


if __name__ == "__main__":
    main()