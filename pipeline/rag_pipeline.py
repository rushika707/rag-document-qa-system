from retriever.faiss_retriever import FAISSRetriever
from pipeline.prompt_builder import build_prompt
from generator.answer_generator import generate_answer


class RAGPipeline:
    def __init__(self, top_k=2):
        """
        Initialize RAG pipeline
        :param top_k: number of chunks to retrieve
        """
        self.retriever = FAISSRetriever()
        self.top_k = top_k

    def answer_question(self, question: str) -> str:
        """
        End-to-end RAG flow:
        1. Retrieve relevant chunks
        2. Validate relevance
        3. Build grounded prompt
        4. Generate answer
        """

        # 🔹 Step 1: Semantic Retrieval with query anchoring
        anchored_query = question + " refund fee money reimbursement policy"
        context_chunks = self.retriever.retrieve(
            query=anchored_query,
            top_k=self.top_k
        )

        # 🔹 Step 2: Handle no retrieval
        if not context_chunks:
            return "The answer is not found in the provided documents."

        # 🔹 Step 3: Relevance safety check (prevents wrong answers)
        joined_context = " ".join(context_chunks).lower()
        if not any(keyword in joined_context for keyword in ["refund", "fee", "money", "reimbursement"]):
            return "The answer is not found in the provided documents."

        # 🔹 Step 4: Limit context size to avoid noise
        context_chunks = context_chunks[:2]

        # 🔹 Step 5: Build constrained prompt
        prompt = build_prompt(context_chunks, question)

        # 🔹 Step 6: Generate grounded answer
        answer = generate_answer(prompt)

        return answer


# -----------------------------
# Run pipeline interactively
# -----------------------------
if __name__ == "__main__":
    rag = RAGPipeline(top_k=2)

    print("\n📘 RAG Question Answering System")
    print("Type 'exit' to quit")

    while True:
        question = input("\n❓ Ask a question: ").strip()

        if question.lower() == "exit":
            print("👋 Exiting RAG system.")
            break

        if not question:
            print("⚠️ Please enter a valid question.")
            continue

        answer = rag.answer_question(question)
        print("\n🧠 Answer:\n", answer)
