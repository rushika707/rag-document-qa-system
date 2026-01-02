import os
import pdfplumber

DATA_DIR = "../data"
OUTPUT_DIR = "../data/extracted_text"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_text_from_pdf(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def extract_text_from_txt(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        return f.read()


def clean_text(text):
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text


def process_documents():
    for file in os.listdir(DATA_DIR):
        file_path = os.path.join(DATA_DIR, file)

        if file.endswith(".pdf"):
            raw_text = extract_text_from_pdf(file_path)

        elif file.endswith(".txt"):
            raw_text = extract_text_from_txt(file_path)

        else:
            continue

        cleaned_text = clean_text(raw_text)

        output_file = os.path.join(
            OUTPUT_DIR, file.replace(".pdf", ".txt")
        )

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(cleaned_text)

        print(f"✅ Processed: {file}")


if __name__ == "__main__":
    process_documents()
