import fitz
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load PDF
pdf_path = "data/transformer_notes.pdf"

doc = fitz.open(pdf_path)

text = ""

for page in doc:
    text += page.get_text()

# Check if PDF contains text
if not text.strip():
    print("No text found in PDF")
    exit()

# Create chunks
chunks = [
    p.strip()
    for p in text.split("\n")
    if p.strip()
]
print(f"Total Chunks: {len(chunks)}")

# Load embedding model
print("\nCreating embeddings...")
model = SentenceTransformer("all-MiniLM-L6-v2")

chunk_embeddings = model.encode(chunks)

print("Embeddings created successfully!")

# User query
query = input("\nAsk a question: ")

query_embedding = model.encode(query)

# Similarity search
scores = cosine_similarity(
    [query_embedding],
    chunk_embeddings
)[0]

# Top 3 results
top_indices = np.argsort(scores)[::-1][:3]

print("\n" + "=" * 80)
print("TOP 3 RELEVANT CHUNKS")
print("=" * 80)

for rank, idx in enumerate(top_indices, start=1):
    print(f"\nRank #{rank}")
    print(f"Similarity Score: {scores[idx]:.4f}")
    print("-" * 80)
    print(chunks[idx])
    print("-" * 80)