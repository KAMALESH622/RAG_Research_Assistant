
import ollama

from utils.semantic_search import search_documents


def generate_answer(question):

    # Retrieve relevant PDF content
    print("\nSearching research documents...")
    context = search_documents(question)

    if not context:
        return "No relevant information found in the research documents."

    # Create AI prompt
    prompt = f"""
You are an AI Research Assistant.

Answer the question using only the research context below.
Give a clear and simple explanation.
If the answer is not available, say so clearly.

Research Context:
{context}

Question:
{question}

Answer:
"""

    # Generate answer using local Ollama model
    print("Generating AI answer using Llama 3.2...")

    try:
        response = ollama.chat(
            model="llama3.2",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "num_ctx": 2048,
                "num_predict": 256,
                "temperature": 0.2
            }
        )

        return response["message"]["content"]

    except Exception as error:
        return f"AI generation failed: {error}"


if __name__ == "__main__":

    question = input("\nAsk your research question: ")

    answer = generate_answer(question)

    print("\n========== AI RESEARCH ASSISTANT ==========")
    print(answer)
    print("==========================================")
