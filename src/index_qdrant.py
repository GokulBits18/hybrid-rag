import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
from src.retrieve import load_chunks

COLLECTION_NAME = "fastapi_docs"


def get_qdrant_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL")
    return QdrantClient(url=url) if url else QdrantClient(path="data/qdrant_db")


def build_index() -> None:
    chunks = load_chunks()
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["contextual_text"] for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    client = get_qdrant_client()
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )

    points = [
        PointStruct(id=idx, vector=vec.tolist(), payload=chunk)
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Indexed {len(points)} chunks into Qdrant collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    build_index()