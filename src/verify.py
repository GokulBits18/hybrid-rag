def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def verify_citations(citations: list[dict], retrieved_chunks: list[dict], min_chars: int = 12) -> dict:
    """
    citations: [{"chunk_id": "...", "quote": "..."}]
    retrieved_chunks: chunk dicts returned by your retriever
    """
    chunk_map = {c["chunk_id"]: _normalize_ws(c["raw_text"]) for c in retrieved_chunks}
    verified, rejected = [], []

    for item in citations:
        cid = item.get("chunk_id", "")
        quote = _normalize_ws(item.get("quote", ""))

        if cid not in chunk_map:
            rejected.append({**item, "reason": "chunk_id not in retrieved set"})
        elif len(quote) < min_chars:
            rejected.append({**item, "reason": "quote too short to verify"})
        elif quote not in chunk_map[cid]:
            rejected.append({**item, "reason": "quote not found verbatim in chunk"})
        else:
            verified.append(item)

    total = len(citations)
    return {
        "verified": verified,
        "rejected": rejected,
        "pass_rate": round(len(verified) / total, 4) if total else 1.0,
    }


if __name__ == "__main__":
    sample_chunks = [
        {
            "chunk_id": "advanced/behind-a-proxy.md::c0",
            "raw_text": "In some situations, you might need to use a proxy server like Traefik or Nginx with a configuration that adds an extra path prefix.",
        }
    ]
    test_citations = [
        {
            "chunk_id": "advanced/behind-a-proxy.md::c0",
            "quote": "use a proxy server like Traefik or Nginx",
        },
        {
            "chunk_id": "advanced/behind-a-proxy.md::c0",
            "quote": "FastAPI automatically configures Nginx for you",  # hallucinated
        },
    ]
    result = verify_citations(test_citations, sample_chunks)
    print("Verified:", len(result["verified"]), "| Rejected:", len(result["rejected"]), "| Pass rate:", result["pass_rate"])
    print("Rejected details:", result["rejected"])