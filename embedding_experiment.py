from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The restaurant is open today.",
    "The restaurant is not open today.",
    "The restaurant serves Italian food.",
    "Python is widely used for data science."
]

# it will give something aroung 384 lenght vector, can say shape/384 dimentions 
embeddings = model.encode(sentences, normalize_embeddings=True)

for sentence, vector in zip(sentences, embeddings):
    print(f"\nSentence: {sentence}")
    print(f"Vector dimensions: {len(vector)}")
    print(f"First 10 values: {vector[:10]}")


# checking for first 2 sentences only for now
similarity = cosine_similarity(
    [embeddings[0]],
    [embeddings[1]]
)[0][0]     

print("\nCosine similarity:")
print(f"{similarity:.4f}")


# To print total similarity matrix, I am going to use np.dot instead of cosine_sim, it does the same job btw and easiler to handle in this case.
# Calculate similarities between every pair of sentences
similarity_matrix = np.dot(embeddings, embeddings.T)

print("\nCOSINE SIMILARITY MATRIX\n")

for i, sentence in enumerate(sentences):
    print(f"{i}: {sentence}")

print("\nSimilarity scores:")

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        print(
            f"Sentence {i} vs Sentence {j}: "
            f"{similarity_matrix[i, j]:.4f}"
        )