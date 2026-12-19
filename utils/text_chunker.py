
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pdf_loader import load_pdf


# Load PDF document
file_path = "documents/AI_Research.pdf"

text = load_pdf(file_path)


# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)


# Split text into chunks
chunks = text_splitter.split_text(text)


# Display results
print("Text Chunking Completed!")
print("Total Chunks:", len(chunks))

for i, chunk in enumerate(chunks[:3]):
    print(f"\nChunk {i + 1}:")
    print(chunk)
