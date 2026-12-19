
import streamlit as st

from utils.rag_answer import generate_answer
from utils.semantic_search import process_uploaded_pdf

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Research Assistant")
st.write("Ask questions about your research documents using RAG and Llama 3.2.")

st.divider()

# PDF Upload
st.subheader("📄 Upload Research PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Process PDF"):

        with st.spinner("Processing your PDF..."):

            try:
                total_chunks = process_uploaded_pdf(uploaded_file)

                st.success("PDF processed successfully!")

                st.write("Total text chunks:", total_chunks)

            except Exception as e:
                st.error(f"PDF processing failed: {e}")

st.divider()

# Ask Questions
st.subheader("💬 Ask Questions")

question = st.text_input(
    "Enter your research question:",
    placeholder="What is the Transformer architecture?"
)

if st.button("Generate Answer"):

    if question.strip():

        with st.spinner("Searching documents and generating answer..."):

            try:
                answer = generate_answer(question)

                st.subheader("AI Generated Answer")
                st.write(answer)

            except Exception as e:
                st.error(f"Error: {e}")

    else:
        st.warning("Please enter a question.")

st.divider()

st.caption(
    "Powered by Python, FAISS, RAG, Sentence Transformers and Ollama."
)
