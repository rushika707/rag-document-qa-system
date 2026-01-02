import os
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

CHUNK_DIR = "../data/chunks"
OUTPUT_DIR = "../embeddings"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load transformer embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def load_chunks():
    texts = []
    filenames = []

    for file in os.listdir(CHUNK_DIR):
        if file.endswith(".txt"):
            with open(os.path.join(CHUNK_DIR, file), "r", encoding="utf-8") as f:
                texts.append(f.read())
                filenames.append(file)

    return texts, filenames


def generate_embeddings():
    texts, filenames = load_chunks()

    print(f"🔹 Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True)

    np.save(os.path.join(OUTPUT_DIR, "chunk_embeddings.npy"), embeddings)
    np.save(os.path.join(OUTPUT_DIR, "chunk_filenames.npy"), filenames)

    print("✅ Embeddings saved successfully!")


if __name__ == "__main__":
    generate_embeddings()
