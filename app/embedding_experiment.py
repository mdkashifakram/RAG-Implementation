from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "Kafka is a distributed message broker.",
    "Kafka is a distributed messaging platform.",
    "Java is an object-oriented programming language."
]

embeddings = model.encode(sentences)

similarity_matrix = cosine_similarity(embeddings)

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        print(
            f"Sentence {i + 1} vs Sentence {j + 1}: "
            f"{similarity_matrix[i][j]:.4f}"
        )