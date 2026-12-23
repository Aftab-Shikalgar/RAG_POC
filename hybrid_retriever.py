from typing import List, Dict, Any


def reciprocal_rank_fusion(retrieval_results: List[List[Dict[str, Any]]], k: int = 60):
    fused_results = {}

    for results in retrieval_results:

        for rank, document in enumerate(results, start=1):

            doc_id = document["id"]

            score = 1 / (k + rank)

            if doc_id not in fused_results:
                fused_results[doc_id] = {
                    **document,
                    "rrf_score": 0.0
                }

            fused_results[doc_id]["rrf_score"] += score

    ranked_results = sorted(
        fused_results.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return ranked_results

def hybrid_retrieve(query: str, sparse_retriever, dense_retriever, reranker, top_k: int = 5, where=None, rrf_k: int = 60):
    # Dense retrieval
    dense_results = dense_retriever(
        query,
        n_results=top_k,
        where=where,
        apply_reranking=False
    )

    # BM25 retrieval
    bm25_results = sparse_retriever.search(
        query,
        top_k=top_k
    )

    # Combine rankings using RRF
    hybrid_results = reciprocal_rank_fusion(
        [dense_results, bm25_results],
        k=rrf_k
    )

    # Prepare query-document pairs
    query_document_pairs = [
        (query, item["document"])
        for item in hybrid_results
    ]

    # 5. Cross-Encoder reranking
    reranker_scores = reranker.predict(query_document_pairs)

    for item, score in zip(hybrid_results, reranker_scores):
        item["reranker_score"] = float(score)

    # 6. Sort using Cross-Encoder scores
    ranked_results = sorted(
        hybrid_results,
        key=lambda item: item["reranker_score"],
        reverse=True
    )

    return ranked_results[:top_k]

if __name__ == "__main__":

    dense_results = [
        {"id": "A", "document": "Document A", "metadata": {"page": 1}},
        {"id": "B", "document": "Document B", "metadata": {"page": 2}},
        {"id": "C", "document": "Document C", "metadata": {"page": 3}}
    ]

    bm25_results = [
        {"id": "C", "document": "Document C", "metadata": {"page": 3}},
        {"id": "D", "document": "Document D", "metadata": {"page": 4}},
        {"id": "A", "document": "Document A", "metadata": {"page": 1}}
    ]

    results = reciprocal_rank_fusion([dense_results, bm25_results])

    for result in results:
        print(result)