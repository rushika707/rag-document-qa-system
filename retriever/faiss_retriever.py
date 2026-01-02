import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Get project root dynamically
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

EMBEDDINGS_PATH = os.path.join(BASE_DIR, "embeddings", "chunk_embeddings.npy")
FILENAMES_PATH = os.path.join(BASE_DIR, "embeddings", "chunk_filenames.npy")
CHUNKS_DIR = os.path.join(BASE_DIR, "data", "chunks")

model = SentenceTransformer("all-MiniLM-L6-v2")


class FAISSRetriever:
    def __init__(self):
        if not os.path.exists(EMBEDDINGS_PATH):
            raise FileNotFoundError(
                "Embeddings not found. Please run Step 5 (generate_embeddings.py) first."
            )

        self.embeddings = np.load(EMBEDDINGS_PATH)
        self.filenames = np.load(FILENAMES_PATH, allow_pickle=True)

        faiss.normalize_L2(self.embeddings)

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings)

    def retrieve(self, query, top_k=3):
        query_embedding = model.encode([query])
        faiss.normalize_L2(query_embedding)

        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for idx in indices[0]:
            chunk_file = self.filenames[idx]
            with open(os.path.join(CHUNKS_DIR, chunk_file), "r", encoding="utf-8") as f:
                results.append(f.read())

        return results
