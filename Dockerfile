FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first to keep the image small and fast on 8 GB RAM
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data/chunks.json ./data/chunks.json

EXPOSE 8000

# Index chunks into Qdrant on startup, then launch FastAPI
CMD ["sh", "-c", "python -m src.index_qdrant && uvicorn src.api:app --host 0.0.0.0 --port 8000"]