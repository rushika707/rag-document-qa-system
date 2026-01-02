import os
import nltk
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('punkt_tab')

INPUT_DIR = "../data/extracted_text"
OUTPUT_DIR = "../data/chunks"

CHUNK_SIZE = 300      # words
OVERLAP = 50          # words

os.makedirs(OUTPUT_DIR, exist_ok=True)


def chunk_text(words, chunk_size, overlap):
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]
        chunks.append(" ".join(chunk))
        start += chunk_size - overlap

    return chunks


def process_files():
    for file in os.listdir(INPUT_DIR):
        if not file.endswith(".txt"):
            continue

        with open(os.path.join(INPUT_DIR, file), "r", encoding="utf-8") as f:
            text = f.read()

        words = word_tokenize(text)
        chunks = chunk_text(words, CHUNK_SIZE, OVERLAP)

        for i, chunk in enumerate(chunks):
            chunk_file = f"{file.replace('.txt','')}_chunk_{i}.txt"
            with open(os.path.join(OUTPUT_DIR, chunk_file), "w", encoding="utf-8") as cf:
                cf.write(chunk)

        print(f"✅ {file}: created {len(chunks)} chunks")


if __name__ == "__main__":
    process_files()
