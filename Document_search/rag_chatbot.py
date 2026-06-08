import os
import fitz
import faiss
import numpy as np
import google.generativeai as genai

from sentence_transformers import SentenceTransformer

# =====================================
# GEMINI SETUP
# =====================================

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("GEMINI_API_KEY not found")
    exit()

genai.configure(api_key=api_key)

llm = genai.GenerativeModel("gemini-2.5-flash")

# =====================================
# LOAD PDF
# =====================================

pdf_path = "data/transformer_notes.pdf"

print("Loading PDF...")

doc = fitz.open(pdf_path)

text = ""

for page in doc:
    text += page.get_text()

if not text.strip():
    print("No text found in PDF")
    exit()

# =====================================
# CHUNKING
# =====================================

paragraphs = [
    p.strip()
    for p in text.split("\n")
    if p.strip()
]

chunks = paragraphs

print(f"Total Chunks: {len(chunks)}")

# =====================================
# EMBEDDING MODEL
# =====================================

print("Loading embedding model...")

embed_model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

print("Creating embeddings...")

embeddings = embed_model.encode(
    chunks,
    normalize_embeddings=True
)

embeddings = np.array(
    embeddings,
    dtype=np.float32
)

# =====================================
# FAISS
# =====================================

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

print(f"Indexed {index.ntotal} chunks")

# =====================================
# ANSWER GENERATION
# =====================================

def generate_answer(question, contexts):

    context_text = "\n\n".join(contexts)

    prompt = f"""
You are a helpful PDF assistant.

Answer ONLY using the information
provided in the context.

If the answer is not present,
say:
"I could not find that information
in the document."

Context:
{context_text}

Question:
{question}

Answer:
"""

    response = llm.generate_content(prompt)

    return response.text

# =====================================
# CHAT LOOP
# =====================================

while True:

    question = input(
        "\nAsk a question (or type exit): "
    )

    if question.lower() == "exit":
        break

    retrieval_query = (
        "Represent this sentence for searching relevant passages: "
        + question
    )

    query_embedding = embed_model.encode(
        [retrieval_query],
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

    retrieved_chunks = []

    for idx in indices[0]:
        retrieved_chunks.append(chunks[idx])

    answer = generate_answer(
        question,
        retrieved_chunks
    )

    print("\n" + "=" * 80)
    print("ANSWER")
    print("=" * 80)
    print(answer)