def build_prompt(context_chunks, question):
    """
    Build a clean, constrained prompt for encoder-decoder models like BART
    """

    cleaned_context = "\n".join(
        f"- {chunk.strip()[:400]}" for chunk in context_chunks
    )

    prompt = f"""
Answer the question using ONLY the information provided below.

Context:
{cleaned_context}

Question:
{question}

Answer (one short factual sentence):
"""

    return prompt.strip()
