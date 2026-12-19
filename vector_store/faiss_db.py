
import faiss
import numpy as np
import json

from pathlib import Path
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# Project folder
BASE_DIR = Path(__file__).resolve().parent.parent

PDF_PATH = BASE_DIR / "documents" / "AI_Research.pdf"
INDEX_PATH = BASE_DIR / "vector_store" / "research.index"
CHUNKS_PATH = BASE_DIR / "vector_store" / "chunks.json"


# Step 1: Load PDF
print("Loading PDF...")

reader = PdfReader(str(PDF_PATH))

text = ""

for page in reader.pages:
    page_text = page.extract_text()

    if page_text:
        text += page_text + "\n"


# Step 2: Split text into chunks
print("Splitting text into chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(text)

print("Total chunks:", len(chunks))


# Step 3: Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# Step 4: Convert chunks into vectors
print("Generating embeddings...")

vectors = model.encode(
    chunks,
    normalize_embeddings=True
)

vectors = np.array(vectors, dtype="float32")


# Step 5: Create FAISS index
print("Creating FAISS database...")

dimension = vectors.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(vectors)


# Step 6: Save database
faiss.write_index(index, str(INDEX_PATH))

with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=2)


print("\nFAISS database created successfully!")
print("Total vectors:", index.ntotal)
print("Vector dimensions:", dimension)
print("Database saved!")
