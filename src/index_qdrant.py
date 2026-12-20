import argparse
import os
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
from src.retrieve import load_chunks

COLLECTION_NAME = "fastapi_docs"


def get_qdrant_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL")
    return QdrantClient(url=url) if url else QdrantClient(path="data/qdrant_db")


def deterministic_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def build_index(force: bool = False) -> None:
    chunks = load_chunks()
    client = get_qdrant_client()

    if not force and client.collection_exists(COLLECTION_NAME):
        existing = client.count(collection_name=COLLECTION_NAME).count
        if existing == len(chunks):
            print(f"Collection '{COLLECTION_NAME}' already has {existing} chunks — skipping re-index (use --force to rebuild).")
            return

    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["contextual_text"] for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    if force and client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
        )

    points = [
        PointStruct(id=deterministic_id(chunk["chunk_id"]), vector=vec.tolist(), payload=chunk)
        for chunk, vec in zip(chunks, vectors)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Upserted {len(points)} deterministic chunks into Qdrant collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force full rebuild of the Qdrant collection")
    args = parser.parse_args()
    build_index(force=args.force)