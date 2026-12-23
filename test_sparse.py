from ingestion.vector_store import collection
from sparse_retriever import SparseRetriever

# Create retriever
retriever = SparseRetriever(collection)

# Load documents
documents = retriever.load_documents()

# Display results
print("Total chunks loaded:", len(documents))

print("\nFirst chunk:")
print(documents[0])

print("\nFirst chunk ID:")
print(documents[0]["id"])

print("\nFirst chunk metadata:")
print(documents[0]["metadata"])

# ======================================================
# Test tokenization
sample_text = "Machine Learning is AWESOME! Python is useful."

tokens = retriever.tokenize(sample_text)

print("\nOriginal text:", sample_text)
print("Tokenized text:", tokens)

# ======================================================
# BM 25 tokenization part

bm25 = retriever.build_index()

print("\n\nBM25 object:", bm25)
print("Indexed documents:", len(retriever.documents))
print("First tokenized document:")
print(retriever.tokenized_corpus[0])

# ======================================================
# BM 25 indexing part
bm25 = retriever.build_index()

print("\nTotal documents:", bm25.corpus_size)
print("Average document length:", bm25.avgdl)

print("\nFirst document's term frequencies:")
print(bm25.doc_freqs[0])

print("\nSample IDF values:")
for term, score in list(bm25.idf.items())[:10]:
    print(term, ":", score)


# =========================================================
# Actual bm25 retrieval


# Build BM25 index
retriever.build_index()

# Search
query = "machine learning"

results = retriever.search(query, top_k=5)

print("\nQuery:", query)
print("Results found:", len(results))

for rank, result in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print("Chunk ID:", result["id"])
    print("BM25 Score:", result["bm25_score"])
    print("Text:", result["document"][:300])
    print("Metadata:", result["metadata"])

print("\n========== EDGE CASE TESTING ==========")

# Test 1: Empty query
result = retriever.search("")
assert result == []
print("Test 1 - Empty query: PASSED")

# Test 2: Query with no matching terms
result = retriever.search("xyzabc123")
assert result == []
print("Test 2 - No matching terms: PASSED")

# Test 3: top_k = 0
result = retriever.search("machine learning", top_k=0)
assert result == []
print("Test 3 - top_k = 0: PASSED")

# Test 4: Negative top_k
result = retriever.search("machine learning", top_k=-5)
assert result == []
print("Test 4 - Negative top_k: PASSED")

# Test 5: Search before building index
unbuilt_retriever = SparseRetriever(collection)

try:
    unbuilt_retriever.search("machine learning")
    print("Test 5 - Unbuilt index: FAILED")
except RuntimeError:
    print("Test 5 - Unbuilt index: PASSED")

print("\n========== TESTING COMPLETED ==========")
