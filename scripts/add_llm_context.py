import json
import os
import time
from pathlib import Path
import httpx

CHUNKS_FILE = Path("data/chunks.json")


def build_doc_overviews(chunks: list[dict]) -> dict[str, str]:
    """Build a short overview per doc from its opening chunks (no raw files needed)."""
    by_doc: dict[str, list[str]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c["raw_text"])
    return {
        doc_id: "\n".join(parts[:2])[:1200]
        for doc_id, parts in by_doc.items()
    }


def post_with_retry(client: httpx.Client, url: str, api_key: str, payload: dict) -> str:
    for _ in range(5):
        resp = client.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
        if resp.status_code == 429:
            print("  Rate limit (429) — waiting 10s...")
            time.sleep(10)
            continue
        resp.raise_for_status()
        return (resp.json()["choices"][0]["message"]["content"] or "").strip()
    resp.raise_for_status()
    return ""


def main() -> None:
    base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "ollama")
    model = os.getenv("LLM_MODEL", "llama3.2:latest")

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    overviews = build_doc_overviews(chunks)
    total = len(chunks)
    done = sum(1 for c in chunks if c.get("llm_contextual_text"))
    print(f"Generating LLM contextual prefixes with {model} ({done}/{total} already done)...")

    system_prompt = (
        "Give a short, succinct context (2 sentences, 40-75 words) to situate this chunk "
        "within the overall FastAPI documentation page for search retrieval. "
        "Include the specific feature, class, or concept it explains. "
        "Output ONLY the context sentences—no preamble like 'Here is the context:'."
    )

    with httpx.Client(timeout=httpx.Timeout(90.0, connect=5.0)) as client:
        for i, chunk in enumerate(chunks, start=1):
            if chunk.get("llm_contextual_text"):
                continue

            doc_overview = overviews.get(chunk["doc_id"], "")
            user_prompt = (
                f"Document: {chunk['title']} ({chunk['doc_id']})\n"
                f"Section: {chunk['section']}\n"
                f"Document overview:\n{doc_overview}\n\n"
                f"Chunk to situate:\n{chunk['raw_text'][:800]}"
            )

            summary = post_with_retry(
                client,
                f"{base_url}/chat/completions",
                api_key,
                {
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": 180,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            chunk["llm_contextual_text"] = f"{summary}\n\n{chunk['raw_text']}"
            done += 1
            print(f"[{done}/{total}] {chunk['chunk_id']} ({len(summary.split())}w)")

            # Checkpoint every 10 chunks so progress is never lost
            if done % 10 == 0:
                CHUNKS_FILE.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    CHUNKS_FILE.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone! Saved LLM contextual summaries for all {total} chunks to {CHUNKS_FILE}.")


if __name__ == "__main__":
    main()