print("Starting Embedding Program...")

from sentence_transformers import SentenceTransformer

print("Loading Embedding Model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model Loaded Successfully!")

sentences = [
    "Artificial Intelligence is growing rapidly.",
    "Machine Learning helps computers learn from data."
]

vectors = model.encode(sentences)

print("Embedding Generation Completed!")
print("Vector Shape:", vectors.shape)
print("First Vector:", vectors[0][:10])