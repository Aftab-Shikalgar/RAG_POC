
from ingestion.vector_store import collection
from sparse_retriever import SparseRetriever
from hybrid_retriever import hybrid_retrieve
from semantic_search import retrieve_documents, reranker 

# Configuration
WHERE_FILTER = {
    "document_id": "DOC_61a7cabf240b"
}

TOP_K = 5

# Build BM25 index once
sparse_retriever = SparseRetriever(collection)
sparse_retriever.build_index(where=WHERE_FILTER)

# Test query
query = "How does machine learning work?"

# Perform hybrid retrieval
results = hybrid_retrieve(
    query=query,
    sparse_retriever=sparse_retriever,
    dense_retriever=retrieve_documents,
    reranker=reranker,
    top_k=TOP_K,
    where=WHERE_FILTER
)

# Display results
print("\n========== HYBRID RETRIEVAL RESULTS ==========")
print("Query:", query)
print("Total results:", len(results))

for rank, result in enumerate(results, start=1):

    print(f"\n{'=' * 50}")
    print(f"Rank: {rank}")
    print("ID:", result["id"])
    print("RRF Score:", round(result["rrf_score"], 6))
    print("Document:", result["document"][:300])
    print("Metadata:", result["metadata"])
