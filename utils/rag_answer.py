
import streamlit as st
import os
from groq import Groq
from utils.semantic_search import search_documents


def generate_answer(question):

    context = search_documents(question)

    if not context:
        return "No relevant information found."

    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return "Groq API key is missing. Add it in Streamlit Secrets."

    prompt = f"""
You are an AI Research Assistant.

Answer the question using the research context below.
Explain clearly and simply.
If the answer is not available in the context, say so.

Research Context:
{context}

Question:
{question}

Answer:
"""

    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=500
        )

        return response.choices[0].message.content

    except Exception as error:
        return f"AI generation failed: {error}"
