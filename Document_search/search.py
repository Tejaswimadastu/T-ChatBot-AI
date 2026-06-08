from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

with open("data/sample.txt", "r", encoding="utf-8") as f:
    text = f.read()

paragraphs = [
    p.strip()
    for p in text.split("\n")
    if p.strip()
]

vectorizer = TfidfVectorizer()

vectors = vectorizer.fit_transform(paragraphs)

query = input("Ask a question: ")

query_vector = vectorizer.transform([query])

scores = cosine_similarity(
    query_vector,
    vectors
)

scores = scores.flatten()

for i, score in enumerate(scores):
    print(f"{score:.4f} -> {paragraphs[i]}")

best_index = scores.argmax()

print("\nBest Match:")
print(paragraphs[best_index])