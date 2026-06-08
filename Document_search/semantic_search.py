from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("data/sample.txt", "r", encoding="utf-8") as f:
    text = f.read()

paragraphs = [
    p.strip()
    for p in text.split("\n")
    if p.strip()
]

doc_embeddings = model.encode(paragraphs)

query = input("Ask a question: ")

query_embedding = model.encode(query)

scores = cosine_similarity(
    [query_embedding],
    doc_embeddings
)[0]

best_index = scores.argmax()

print("\nMost Relevant Paragraph:\n")
print(paragraphs[best_index])

print("\nSimilarity Score:")
print(scores[best_index])