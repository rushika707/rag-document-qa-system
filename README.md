📘 Retrieval-Augmented Generation (RAG) Based Document Question Answering System
🔍 Project Overview

This project implements an end-to-end Retrieval-Augmented Generation (RAG) based Question Answering System that answers user questions only using the information present in uploaded documents.

Unlike traditional language models that generate answers from pre-trained knowledge, this system retrieves relevant document content first and then generates grounded, factual answers, thereby significantly reducing hallucination.

The system is built from scratch using Python and PyTorch, aligned with an undergraduate Deep Learning and NLP syllabus.

🎯 Objectives

Accept PDF and text documents as knowledge sources

Convert documents into semantic vector representations

Retrieve the most relevant document chunks for a given query

Generate answers only from retrieved content

Prevent hallucinations and unsupported answers

Provide a simple web-based UI for real-time interaction

🧠 System Architecture
Documents (PDF/TXT)
        ↓
Text Extraction & Cleaning
        ↓
Text Chunking (with overlap)
        ↓
Transformer-based Embeddings (Sentence-BERT)
        ↓
Vector Database (FAISS)
        ↓
Semantic Retrieval (Top-k Chunks)
        ↓
Prompt Augmentation
        ↓
Transformer Answer Generator (BART)
        ↓
Final Grounded Answer

🧩 Technology Stack
Component	Technology
Programming Language	Python
Deep Learning Framework	PyTorch
Embeddings	Sentence-BERT (all-MiniLM-L6-v2)
Vector Search	FAISS
Answer Generator	BART (Encoder–Decoder Transformer)
UI	Streamlit
PDF Processing	pdfplumber
NLP Utilities	NLTK
📁 Project Structure
RAG_Project/
│
├── app/                    # Streamlit UI
│   └── app.py
│
├── data/                   # Input documents
│
├── preprocessing/          # Text extraction & chunking
│   ├── extract_text.py
│   └── chunk_text.py
│
├── embeddings/             # Embedding generation
│   └── generate_embeddings.py
│
├── retriever/              # FAISS retrieval
│   └── faiss_retriever.py
│
├── generator/              # Answer generation model
│   └── answer_generator.py
│
├── pipeline/               # End-to-end RAG pipeline
│   ├── prompt_builder.py
│   └── rag_pipeline.py
│
├── requirements.txt
├── README.md
└── .gitignore

🔁 End-to-End Workflow

Upload Documents

PDF or TXT files are added to the data/ directory

Preprocessing

Extracts and cleans raw text from documents

Chunking

Splits text into overlapping chunks to preserve context

Embedding Generation

Converts chunks into dense semantic vectors using Transformers

Vector Retrieval

Uses FAISS to retrieve the most relevant chunks for a query

Prompt Augmentation

Combines retrieved chunks with the user question

Answer Generation

Encoder–Decoder Transformer generates a grounded answer

▶️ How to Run the Project
1️⃣ Clone the Repository
cd rag-document-qa-system

2️⃣ Create & Activate Virtual Environment
python -m venv rag_env
rag_env\Scripts\activate   # Windows

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Run Backend Pipeline (After Adding Documents)
python preprocessing/extract_text.py
python preprocessing/chunk_text.py
python embeddings/generate_embeddings.py

5️⃣ Run Streamlit Web App
python -m streamlit run app/app.py


Open browser at:
👉 http://localhost:8501

🧪 Example Usage

Question:

What is the refund period?

Answer (if present in documents):

Students must submit the refund application within thirty days from the date of the examination.

Answer (if not present):

The answer is not found in the provided documents.

📊 Evaluation & Observations

RAG significantly reduces hallucinations compared to generation-only models

Smaller chunk sizes improve precision but may lose context

Increasing top-k improves recall but may introduce noise

Prompt structure strongly affects answer quality

📚 Syllabus Mapping (Deep Learning)
Syllabus Unit	Project Component
RNNs & LSTM	Baseline QA motivation
Attention	Context focusing
Encoder–Decoder	BART Answer Generator
Transformers	BERT & BART
Self-Supervised Learning	Pretrained embeddings
NLP Pipeline	End-to-end RAG system
⚠️ Limitations

Requires re-generating embeddings after adding new documents

Performance depends on document quality

Not optimized for extremely large document collections

🚀 Future Improvements

Automatic embedding refresh from UI

Hybrid retrieval (BM25 + Vector Search)

Multi-document reasoning

Deployment on cloud platforms

Support for multilingual documents

🏁 Conclusion

This project demonstrates a modern, practical NLP system that combines Deep Learning fundamentals with real-world RAG architecture. It is suitable for academic evaluation, internships, and real-world knowledge-based applications.

👤 Author

Rushika Sree
B.Tech – Artificial Intelligence & Data Science
CBIT, Hyderabad