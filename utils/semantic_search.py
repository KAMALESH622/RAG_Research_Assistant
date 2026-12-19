
import faiss
import json
import numpy as np

from pathlib import Path
from io import BytesIO
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent

INDEX_PATH = BASE_DIR / "vector_store" / "research.index"
CHUNKS_PATH = BASE_DIR / "vector_store" / "chunks.json"

print("Loading FAISS database...")

index = faiss.read_index(str(INDEX_PATH))

with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Semantic Search Engine Ready!")


def process_uploaded_pdf(uploaded_file):
    global index, chunks

    print("Reading uploaded PDF...")

    reader = PdfReader(BytesIO(uploaded_file.getvalue()))

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    if not text.strip():
        raise ValueError("No readable text found in this PDF.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    vectors = model.encode(
        chunks,
        normalize_embeddings=True
    )

    vectors = np.array(vectors, dtype="float32")

    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    return len(chunks)


def search_documents(question, top_k=3):

    question_vector = model.encode(
        [question],
        normalize_embeddings=True
    )

    question_vector = question_vector.astype("float32")

    scores, indices = index.search(question_vector, min(top_k, len(chunks)))

    results = []

    for idx in indices[0]:
        if idx != -1:
            results.append(chunks[idx])

    return "\n\n".join(results)
