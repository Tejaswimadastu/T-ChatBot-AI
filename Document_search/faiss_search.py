import fitz
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# -----------------------
# Load PDF
# -----------------------

pdf_path = "data/transformer_notes.pdf"

doc = fitz.open(pdf_path)

text = ""

for page in doc:
    text += page.get_text()

if not text.strip():
    print("No text found in PDF")
    exit()

# -----------------------
# Better Chunking
# -----------------------

paragraphs = [
    p.strip()
    for p in text.split("\n")
    if p.strip()
]

chunks = paragraphs

print(f"Total Chunks: {len(chunks)}")

# -----------------------
# Better Embedding Model
# -----------------------

print("Loading embedding model...")

model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

print("Creating embeddings...")

embeddings = model.encode(
    chunks,
    normalize_embeddings=True
)

embeddings = np.array(
    embeddings,
    dtype=np.float32
)

print("Embeddings created!")

# -----------------------
# Build FAISS Index
# -----------------------

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

print(f"Indexed {index.ntotal} chunks")

# -----------------------
# Ask Questions
# -----------------------

while True:

    query = input("\nAsk a question (or type exit): ")

    if query.lower() == "exit":
        break

    query = (
        "Represent this sentence for searching relevant passages: "
        + query
    )

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    query_embedding = np.array(
        query_embedding,
        dtype=np.float32
    )

    k = min(3, len(chunks))

    scores, indices = index.search(
        query_embedding,
        k
    )

    print("\n" + "=" * 80)
    print("TOP RESULTS")
    print("=" * 80)

    for rank, idx in enumerate(indices[0], start=1):

        print(f"\nRank #{rank}")
        print(f"Similarity Score: {scores[0][rank-1]:.4f}")

        print("-" * 80)
        print(chunks[idx])
        print("-" * 80)