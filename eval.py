import argparse
import json
import os
import random
import re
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

HARD_NEAR_MISSES = [
    "How do I define a Starlette Route table without using decorators?",
    "How do I use Pydantic v2 model_validator with mode='after' in a standalone script?",
    "How do I parse a raw JSON list with Pydantic TypeAdapter outside any web framework?",
    "How do I attach a Flask before_request hook to a Blueprint?",
    "How do I configure SQLAlchemy 2.0 async_sessionmaker with expire_on_commit=False?",
    "How do I tune Gunicorn UvicornWorker keep-alive timeout flags?",
    "How do I write a Starlette BackgroundTask directly on a PlainTextResponse?",
    "How do I use Pydantic Field(alias=...) with populate_by_name in v2?",
    "How do I register a custom error handler in Flask using app.errorhandler(404)?",
    "How do I run Alembic autogenerate migrations against an async PostgreSQL engine?",
]


def load_eval_with_near_misses() -> list[dict]:
    items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    existing = {q["query"] for q in items}
    added = False
    for q in HARD_NEAR_MISSES:
        if q not in existing:
            items.append(
                {
                    "query": q,
                    "in_scope": False,
                    "type": "hard_near_miss",
                    "expected_chunk_id": None,
                    "expected_doc": None,
                    "expected_section": None,
                }
            )
            added = True
    if added:
        EVAL_FILE.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return items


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


def _f1_at(in_scores: list[float], out_scores: list[float], threshold: float) -> tuple[float, float, float]:
    tp = sum(s >= threshold for s in in_scores)
    fp = sum(s >= threshold for s in out_scores)
    fn = sum(s < threshold for s in in_scores)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return f1, prec, rec


def calibrate_threshold_heldout(retriever: HybridRetriever, all_items: list[dict]) -> float:
    in_scores, out_scores = [], []
    for item in all_items:
        top3 = retriever.search(item["query"], mode="hybrid", top_k=3)
        score = retriever.score_relevance(item["query"], top3)
        (in_scores if item["in_scope"] else out_scores).append(score)

    rng = random.Random(42)
    in_shuffled = list(in_scores)
    out_shuffled = list(out_scores)
    rng.shuffle(in_shuffled)
    rng.shuffle(out_shuffled)

    in_cut = int(len(in_shuffled) * 0.6)
    out_cut = int(len(out_shuffled) * 0.6)
    in_train, in_test = in_shuffled[:in_cut], in_shuffled[in_cut:]
    out_train, out_test = out_shuffled[:out_cut], out_shuffled[out_cut:]

    # Fit threshold ONLY on 60% calibration split
    best_t, best_train_f1 = 0.05, -1.0
    for step in range(5, 96, 5):
        t = step / 100.0
        f1, _, _ = _f1_at(in_train, out_train, t)
        if f1 > best_train_f1:
            best_t, best_train_f1 = t, f1

    test_f1, test_prec, test_rec = _f1_at(in_test, out_test, best_t)

    print("\n## Relevance Threshold Calibration (60/40 held-out split, top-3 FlashRank gate)")
    print(f"- In-scope ({len(in_scores)} queries):  min={min(in_scores):.3f}, median={statistics.median(in_scores):.3f}, max={max(in_scores):.3f}")
    print(f"- Out-of-scope ({len(out_scores)} queries, incl. 10 hard near-misses): min={min(out_scores):.3f}, median={statistics.median(out_scores):.3f}, max={max(out_scores):.3f}")
    print(f"- **Calibrated threshold (60% train, n={len(in_train)+len(out_train)}):** `{best_t:.2f}` (Train F1={best_train_f1:.3f})")
    print(f"- **Held-out test (40% unseen, n={len(in_test)+len(out_test)}):** F1={test_f1:.3f}, Precision={test_prec:.3f}, Recall={test_rec:.3f}")

    PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    plt.hist(in_scores, bins=15, alpha=0.7, label=f"In-scope (n={len(in_scores)})", color="#00B4D8")
    plt.hist(out_scores, bins=15, alpha=0.7, label=f"Out-of-scope + near-misses (n={len(out_scores)})", color="#8A2BE2")
    plt.axvline(best_t, color="#FF4C45", linestyle="--", linewidth=2, label=f"Calibrated threshold = {best_t:.2f} (Held-out F1={test_f1:.2f})")
    plt.xlabel("FlashRank Max Top-3 Relevance Score")
    plt.ylabel("Query Count")
    plt.title("In-Scope vs Out-of-Scope (incl. Near-Misses) Score Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=150)
    plt.close()
    print(f"- Saved distribution plot to `{PLOT_FILE}`")
    return best_t


def evaluate_end_to_end_llm(retriever: HybridRetriever, in_scope: list[dict], sample_n: int = 10) -> None:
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

    sample = random.Random(42).sample(in_scope, k=min(sample_n, len(in_scope)))
    pass_rates, faithful_scores = [], []
    parse_failures = 0

    with httpx.Client(timeout=httpx.Timeout(90.0, connect=5.0)) as client:
        for item in sample:
            retrieved = retriever.search(item["query"], mode="hybrid", top_k=3)
            # Pass FULL raw_text of each chunk (no [:500] truncation)
            context = "\n\n".join(f"[{c['chunk_id']}]:\n{c['raw_text']}" for c in retrieved)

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
            raw = (gen_data["choices"][0]["message"]["content"] or "").strip()
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            parsed = None
            if match:
                try:
                    parsed = json.loads(match.group(0))
                except json.JSONDecodeError:
                    parsed = None

            # Count JSON parse failures as 0.0 instead of dropping from denominator
            if not isinstance(parsed, dict):
                parse_failures += 1
                pass_rates.append(0.0)
                faithful_scores.append(0.0)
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
            verdict = (judge_data["choices"][0]["message"]["content"] or "").strip().upper()
            faithful_scores.append(1.0 if "YES" in verdict else 0.0)

    n = len(sample)
    print(f"\n## End-to-End Generation Metrics (random sample n={n}, seed=42, model={model})")
    print(f"- **JSON Parse Failures (counted as 0):** {parse_failures}/{n}")
    print(f"- **Verbatim Citation Pass Rate:**        {sum(pass_rates) / n:.1%}")
    print(f"- **Answer Faithfulness Rate:**           {sum(faithful_scores) / n:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-llm", action="store_true", help="Also evaluate citation pass rate and faithfulness")
    parser.add_argument("--llm-sample", type=int, default=10, help="Random sample size for LLM eval")
    args = parser.parse_args()

    chunks = load_chunks()
    all_items = load_eval_with_near_misses()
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
        ("Hybrid RRF + Reranker (structural)", ctx_ret, "hybrid_rerank"),
    ]

    if all(c.get("llm_contextual_text") for c in chunks):
        llm_ctx_ret = HybridRetriever(chunks, model=model, text_field="llm_contextual_text", ranker=ranker)
        configs.append(("Hybrid RRF (LLM contextual)", llm_ctx_ret, "hybrid"))
        configs.append(("Hybrid RRF + Reranker (LLM contextual)", llm_ctx_ret, "hybrid_rerank"))

    print("| Pipeline Variant | Doc R@5 | Section R@5 | Chunk R@5 | Chunk MRR@5 | Median Latency |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, ret, mode in configs:
        m = evaluate_retrieval(ret, in_scope, mode=mode, top_k=5)
        print(
            f"| {name} | {m['doc_r5']:.1%} | {m['sec_r5']:.1%} | "
            f"{m['chunk_r5']:.1%} | {m['chunk_mrr']:.3f} | {m['median_ms']:.1f} ms |"
        )

    if out_scope:
        calibrate_threshold_heldout(ctx_ret, all_items)

    if args.with_llm:
        evaluate_end_to_end_llm(ctx_ret, in_scope, sample_n=args.llm_sample)


if __name__ == "__main__":
    main()