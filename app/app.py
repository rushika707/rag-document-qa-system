
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from pipeline.rag_pipeline import RAGPipeline

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="RAG Question Answering System",
    page_icon="📘",
    layout="wide"
)

st.title("📘 Retrieval-Augmented Question Answering System")
st.write("Ask questions based on uploaded documents. Answers are generated **only from the documents**.")

# -----------------------------
# Initialize RAG Pipeline
# -----------------------------
@st.cache_resource
def load_rag_pipeline():
    return RAGPipeline(top_k=2)

rag = load_rag_pipeline()

# -----------------------------
# Sidebar: Document Upload
# -----------------------------
st.sidebar.header("📂 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

DATA_DIR = "data"

if uploaded_files:
    for uploaded_file in uploaded_files:
        file_path = os.path.join(DATA_DIR, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
    st.sidebar.success("Documents uploaded successfully!")

    st.sidebar.info(
        "⚠️ After uploading new documents, please re-run preprocessing, chunking, and embeddings "
        "to update the knowledge base."
    )

# -----------------------------
# Main Area: Question Answering
# -----------------------------
st.header("❓ Ask a Question")

question = st.text_input("Enter your question here")

if st.button("Get Answer"):
    if not question.strip():
        st.warning("Please enter a valid question.")
    else:
        with st.spinner("🔍 Retrieving information and generating answer..."):
            answer = rag.answer_question(question)

        st.subheader("🧠 Answer")
        st.write(answer)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption(
    "This system uses Retrieval-Augmented Generation (RAG) with Transformer models "
    "to provide grounded, factual answers."
)
