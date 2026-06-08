from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

s1 = model.encode("Machine Learning")
s2 = model.encode("ML")
s3 = model.encode("Football")

print(
    cosine_similarity([s1], [s2])[0][0]
)

print(
    cosine_similarity([s1], [s3])[0][0]
)