import json
import re
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_FILE = Path("data/chunks.json")

CHUNK_WORDS = 160
OVERLAP_WORDS = 35
MIN_WORDS = 15


def clean_heading(text: str) -> str:
    return re.sub(r"\s*\{\s*#.*?\}\s*$", "", text).strip()


def parse_markdown_sections(text: str, fallback_title: str) -> tuple[str, list[tuple[str, str]]]:
    """Split Markdown by headings while ignoring '#' comments inside code fences."""
    title = fallback_title
    current_section = "Overview"
    sections: list[tuple[str, list[str]]] = []
    buffer: list[str] = []
    in_code_block = False

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            buffer.append(line)
            continue

        if not in_code_block:
            h1 = re.match(r"^#\s+(.+)$", stripped)
            h_sub = re.match(r"^#{2,3}\s+(.+)$", stripped)

            if h1 and title == fallback_title:
                title = clean_heading(h1.group(1))
                continue

            if h_sub:
                if buffer:
                    sections.append((current_section, buffer))
                    buffer = []
                current_section = clean_heading(h_sub.group(1))
                continue

        buffer.append(line)

    if buffer:
        sections.append((current_section, buffer))

    return title, [(sec, "\n".join(lines).strip()) for sec, lines in sections if "\n".join(lines).strip()]


def chunk_with_overlap(text: str, chunk_words: int = CHUNK_WORDS, overlap_words: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if len(words) < MIN_WORDS:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]

    chunks: list[str] = []
    step = chunk_words - overlap_words
    for start in range(0, len(words), step):
        window = words[start : start + chunk_words]
        if len(window) < MIN_WORDS and chunks:
            break
        chunks.append(" ".join(window))
        if start + chunk_words >= len(words):
            break
    return chunks


def build_contextual_prefix(doc_id: str, title: str, section: str) -> str:
    """Fast, zero-cost structural prefix. Later you can swap in an LLM-generated summary here."""
    return f"FastAPI documentation — Page: {title} | Section: {section} | Source: {doc_id}."


def ingest_all() -> None:
    md_files = sorted(RAW_DIR.rglob("*.md"))
    all_chunks: list[dict] = []

    for md_path in md_files:
        doc_id = md_path.relative_to(RAW_DIR).as_posix()
        raw_md = md_path.read_text(encoding="utf-8", errors="ignore")
        fallback_title = md_path.stem.replace("-", " ").title()

        title, sections = parse_markdown_sections(raw_md, fallback_title)
        chunk_idx = 0

        for section, body in sections:
            for piece in chunk_with_overlap(body):
                prefix = build_contextual_prefix(doc_id, title, section)
                all_chunks.append(
                    {
                        "chunk_id": f"{doc_id}::c{chunk_idx}",
                        "doc_id": doc_id,
                        "title": title,
                        "section": section,
                        "raw_text": piece,
                        "contextual_text": f"{prefix}\n\n{piece}",
                    }
                )
                chunk_idx += 1

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    avg_words = sum(len(c["raw_text"].split()) for c in all_chunks) / max(len(all_chunks), 1)
    print(f"Processed {len(md_files)} files -> {len(all_chunks)} chunks (avg {avg_words:.1f} words/chunk)")
    print(f"Saved to {OUT_FILE}\n")

    if all_chunks:
        sample = all_chunks[0]
        print("Sample chunk:")
        print(f"  chunk_id : {sample['chunk_id']}")
        print(f"  title    : {sample['title']} > {sample['section']}")
        print(f"  indexed  : {sample['contextual_text'][:180]}...")


if __name__ == "__main__":
    ingest_all()