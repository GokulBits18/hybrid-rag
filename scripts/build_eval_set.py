import json
import os
from pathlib import Path
import httpx
from src.retrieve import load_chunks

OUT_FILE = Path("data/eval_set.json")

OUT_OF_SCOPE_QUESTIONS = [
    "What is the difference between TCP and UDP?",
    "How do I configure Django ORM migrations for PostgreSQL?",
    "How do I register a Blueprint in Flask?",
    "Explain how React useEffect cleanup functions work.",
    "What causes a deadlock in a relational database?",
    "How do I reverse a linked list in Python?",
    "What is the capital city of Japan?",
    "How does HTTPS TLS certificate pinning work in Android?",
    "How do I center a div using CSS Flexbox?",
    "What is the time complexity of quicksort in the worst case?",
    "How do I create a Docker multi-stage build for Go?",
    "Explain the difference between L1 and L2 regularization.",
]


def pick_diverse_chunks(chunks: list[dict], target: int = 40) -> list[dict]:
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        if len(c["raw_text"].split()) >= 45:
            by_doc.setdefault(c["doc_id"], []).append(c)

    selected: list[dict] = []
    # Round-robin across docs so all 37 docs are represented
    round_idx = 0
    doc_ids = sorted(by_doc.keys())
    while len(selected) < target:
        added = False
        for doc_id in doc_ids:
            if round_idx < len(by_doc[doc_id]):
                selected.append(by_doc[doc_id][round_idx])
                added = True
                if len(selected) >= target:
                    break
        if not added:
            break
        round_idx += 1
    return selected


def generate_question(client: httpx.Client, chunk: dict, qtype: str) -> str:
    base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "ollama")
    model = os.getenv("LLM_MODEL", "llama3.2:latest")

    if qtype == "paraphrased":
        instruction = (
            "Write ONE concise, natural developer question answered by this FastAPI doc chunk. "
            "Paraphrase the concept in your own words and DO NOT copy the section title word-for-word. "
            "Return ONLY the question text, nothing else."
        )
    else:
        instruction = (
            "Write ONE concise developer question answered by this FastAPI doc chunk that includes "
            "an exact parameter name, class name, decorator, status code, or CLI flag from the text. "
            "Return ONLY the question text, nothing else."
        )

    resp = client.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "temperature": 0.3,
            "max_tokens": 60,
            "messages": [
                {"role": "system", "content": instruction},
                {
                    "role": "user",
                    "content": f"Title: {chunk['title']} > {chunk['section']}\n\n{chunk['raw_text'][:600]}",
                },
            ],
        },
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip().strip('"')


def main() -> None:
    chunks = load_chunks()
    selected = pick_diverse_chunks(chunks, target=40)
    eval_items: list[dict] = []

    with httpx.Client(timeout=httpx.Timeout(90.0, connect=5.0)) as client:
        for i, chunk in enumerate(selected):
            qtype = "paraphrased" if i % 2 == 0 else "exact"
            try:
                q = generate_question(client, chunk, qtype)
            except Exception as exc:
                print(f"Skipping {chunk['chunk_id']} ({exc})")
                continue

            eval_items.append(
                {
                    "query": q,
                    "in_scope": True,
                    "type": qtype,
                    "expected_chunk_id": chunk["chunk_id"],
                    "expected_doc": chunk["doc_id"],
                    "expected_section": chunk["section"],
                }
            )
            print(f"[{len(eval_items)}/40] ({qtype}) {q}")

    for q in OUT_OF_SCOPE_QUESTIONS:
        eval_items.append(
            {
                "query": q,
                "in_scope": False,
                "type": "out_of_scope",
                "expected_chunk_id": None,
                "expected_doc": None,
                "expected_section": None,
            }
        )

    OUT_FILE.write_text(json.dumps(eval_items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(eval_items)} questions (40 in-scope + {len(OUT_OF_SCOPE_QUESTIONS)} out-of-scope) to {OUT_FILE}")


if __name__ == "__main__":
    main()