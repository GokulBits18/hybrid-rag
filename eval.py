import argparse
import json
import os
import statistics
import time
from pathlib import Path

import httpx
import matplotlib.pyplot as plt
from flashrank import Ranker
from sentence_transformers import SentenceTransformer

from src.retrieve import HybridRetriever, load_chunks
from src.verify import verify_citations

EVAL_FILE = Path("data/eval_set.json")
PLOT_FILE = Path("docs/threshold_distribution.png")


def evaluate_retrieval(retriever: HybridRetriever, in_scope: list[dict], mode: str, top_k: int = 5) -> dict:
    doc_hits, sec_hits, chunk_hits, chunk_rr, latencies_ms = [], [], [], [], []

    for item in in_scope:
        t0 = time.perf_counter()
        results = retriever.search(item["query"], mode=mode, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        ret_docs = [r["doc_id"] for r in results]
        ret_secs = [(r["doc_id"], r["section"]) for r in results]
        ret_chunks = [r["chunk_id"] for r in results]

        doc_hits.append(1.0 if item["expected_doc"] in ret_docs else 0.0)
        sec_hits.append(1.0 if (item["expected_doc"], item["expected_section"]) in ret_secs else 0.0)

        exp_cid = item.get("expected_chunk_id")
        if exp_cid and exp_cid in ret_chunks:
            rank = ret_chunks.index(exp_cid) + 1
            chunk_hits.append(1.0)
            chunk_rr.append(1.0 / rank)
        else:
            chunk_hits.append(0.0)
            chunk_rr.append(0.0)

    n = max(len(in_scope), 1)
    return {
        "doc_r5": sum(doc_hits) / n,
        "sec_r5": sum(sec_hits) / n,
        "chunk_r5": sum(chunk_hits) / n,
        "chunk_mrr": sum(chunk_rr) / n,
        "median_ms": statistics.median(latencies_ms),
    }


def calibrate_threshold(retriever: HybridRetriever, all_items: list[dict]) -> float:
    in_scores, out_scores = [], []
    for item in all_items:
        hits = retriever.search(item["query"], mode="hybrid_rerank", top_k=1, candidate_k=10)
        score = hits[0]["score"] if hits else 0.0
        (in_scores if item["in_scope"] else out_scores).append(score)

    best_t, best_f1, best_stats = 0.25, -1.0, (0.0, 0.0)
    for step in range(5, 96, 5):
        t = step / 100.0
        tp = sum(s >= t for s in in_scores)
        fp = sum(s >= t for s in out_scores)
        fn = sum(s < t for s in in_scores)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_t, best_f1, best_stats = t, f1, (prec, rec)

    print("\n## Relevance Threshold Calibration (FlashRank top-1 score)")
    print(f"- In-scope ({len(in_scores)} queries):  min={min(in_scores):.3f}, median={statistics.median(in_scores):.3f}, max={max(in_scores):.3f}")
    print(f"- Out-of-scope ({len(out_scores)} queries): min={min(out_scores):.3f}, median={statistics.median(out_scores):.3f}, max={max(out_scores):.3f}")
    print(f"- **Optimal threshold:** `{best_t:.2f}` (F1={best_f1:.3f}, Precision={best_stats[0]:.3f}, Recall={best_stats[1]:.3f})")

    PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    plt.hist(in_scores, bins=15, alpha=0.7, label=f"In-scope (n={len(in_scores)})", color="#00B4D8")
    plt.hist(out_scores, bins=15, alpha=0.7, label=f"Out-of-scope (n={len(out_scores)})", color="#8A2BE2")
    plt.axvline(best_t, color="#FF4C45", linestyle="--", linewidth=2, label=f"Optimal threshold = {best_t:.2f} (F1={best_f1:.2f})")
    plt.xlabel("FlashRank Top-1 Relevance Score")
    plt.ylabel("Query Count")
    plt.title("In-Scope vs Out-of-Scope FlashRank Score Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=150)
    plt.close()
    print(f"- Saved distribution plot to `{PLOT_FILE}`")
    return best_t


def evaluate_end_to_end_llm(retriever: HybridRetriever, in_scope: list[dict], sample_n: int = 10) -> None:
    import re

    base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "ollama")
    model = os.getenv("LLM_MODEL", "llama3.2:latest")

    def post_chat(client: httpx.Client, payload: dict) -> dict:
        for _ in range(4):
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
            if resp.status_code == 429:
                print("Rate limit hit (429) — waiting 10s before retry...")
                time.sleep(10)
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()
        return {}

    pass_rates, faithful_scores = [], []
    with httpx.Client(timeout=httpx.Timeout(90.0, connect=5.0)) as client:
        for item in in_scope[:sample_n]:
            retrieved = retriever.search(item["query"], mode="hybrid", top_k=3)
            context = "\n\n".join(f"[{c['chunk_id']}]:\n{c['raw_text'][:500]}" for c in retrieved)

            gen_data = post_chat(
                client,
                {
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": 2048,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Answer using ONLY the provided chunks. Output ONLY raw JSON (no markdown) "
                                "with keys 'answer' and 'citations' ([{\"chunk_id\": \"...\", \"quote\": \"...\"}]). "
                                "Every quote must be copied word-for-word from that exact chunk_id."
                            ),
                        },
                        {"role": "user", "content": f"Question: {item['query']}\n\nChunks:\n{context}"},
                    ],
                },
            )
            raw = gen_data["choices"][0]["message"]["content"]
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                continue
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue

            answer = parsed.get("answer", "")
            check = verify_citations(parsed.get("citations", []), retrieved)
            pass_rates.append(check["pass_rate"])

            judge_data = post_chat(
                client,
                {
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": 1024,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a strict faithfulness judge. Reply ONLY 'YES' if every factual claim "
                                "in the Answer is directly supported by the Context, otherwise reply 'NO'."
                            ),
                        },
                        {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}"},
                    ],
                },
            )
            verdict = judge_data["choices"][0]["message"]["content"].strip().upper()
            faithful_scores.append(1.0 if "YES" in verdict else 0.0)

    if pass_rates:
        print(f"\n## End-to-End Generation Metrics (n={len(pass_rates)} queries, model={model})")
        print(f"- **Verbatim Citation Pass Rate:** {sum(pass_rates) / len(pass_rates):.1%}")
        print(f"- **Answer Faithfulness Rate:**    {sum(faithful_scores) / len(faithful_scores):.1%}")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-llm", action="store_true", help="Also evaluate citation pass rate and faithfulness")
    parser.add_argument("--llm-sample", type=int, default=10, help="Number of queries for LLM faithfulness eval")
    args = parser.parse_args()

    chunks = load_chunks()
    all_items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    in_scope = [q for q in all_items if q.get("in_scope", True)]
    out_scope = [q for q in all_items if not q.get("in_scope", True)]

    print(f"Loaded {len(chunks)} chunks | Eval set: {len(in_scope)} in-scope, {len(out_scope)} out-of-scope\n")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    plain_ret = HybridRetriever(chunks, model=model, text_field="raw_text")
    ctx_ret = HybridRetriever(chunks, model=model, text_field="contextual_text", ranker=ranker)

    configs = [
        ("BM25 (plain)", plain_ret, "bm25"),
        ("Dense (plain)", plain_ret, "dense"),
        ("Hybrid RRF (plain)", plain_ret, "hybrid"),
        ("Hybrid RRF (structural prefix)", ctx_ret, "hybrid"),
    ]

    if all(c.get("llm_contextual_text") for c in chunks):
        llm_ctx_ret = HybridRetriever(chunks, model=model, text_field="llm_contextual_text", ranker=ranker)
        configs.append(("Hybrid RRF (LLM contextual)", llm_ctx_ret, "hybrid"))
        configs.append(("Hybrid RRF + Reranker (LLM contextual)", llm_ctx_ret, "hybrid_rerank"))
    else:
        configs.append(("Hybrid RRF + Reranker (structural)", ctx_ret, "hybrid_rerank"))

    print("| Pipeline Variant | Doc R@5 | Section R@5 | Chunk R@5 | Chunk MRR@5 | Median Latency |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, ret, mode in configs:
        m = evaluate_retrieval(ret, in_scope, mode=mode, top_k=5)
        print(
            f"| {name} | {m['doc_r5']:.1%} | {m['sec_r5']:.1%} | "
            f"{m['chunk_r5']:.1%} | {m['chunk_mrr']:.3f} | {m['median_ms']:.1f} ms |"
        )

    if out_scope:
        calibrate_threshold(ctx_ret, all_items)

    if args.with_llm:
        evaluate_end_to_end_llm(ctx_ret, in_scope, sample_n=args.llm_sample)


if __name__ == "__main__":
    main()