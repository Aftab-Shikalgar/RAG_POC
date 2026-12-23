
from hybrid_retriever import (
    reciprocal_rank_fusion,
    hybrid_retrieve
)


def test_rrf_combines_rankings():

    dense_results = [
        {"id": "A", "document": "Document A", "metadata": {}},
        {"id": "B", "document": "Document B", "metadata": {}}
    ]

    bm25_results = [
        {"id": "B", "document": "Document B", "metadata": {}},
        {"id": "C", "document": "Document C", "metadata": {}}
    ]

    results = reciprocal_rank_fusion(
        [dense_results, bm25_results]
    )

    result_ids = [result["id"] for result in results]

    assert len(result_ids) == 3
    assert len(result_ids) == len(set(result_ids))
    assert result_ids[0] == "B"


def test_rrf_accumulates_scores():

    dense_results = [
        {"id": "A", "document": "Document A", "metadata": {}}
    ]

    bm25_results = [
        {"id": "A", "document": "Document A", "metadata": {}}
    ]

    results = reciprocal_rank_fusion(
        [dense_results, bm25_results]
    )

    expected_score = (1 / 61) + (1 / 61)

    assert results[0]["rrf_score"] == expected_score


def test_rrf_preserves_document_data():

    dense_results = [
        {
            "id": "A",
            "document": "Sample document",
            "metadata": {"page": 2}
        }
    ]

    results = reciprocal_rank_fusion([dense_results])

    assert results[0]["id"] == "A"
    assert results[0]["document"] == "Sample document"
    assert results[0]["metadata"] == {"page": 2}
    assert "rrf_score" in results[0]


def test_rrf_sorts_by_score():

    dense_results = [
        {"id": "A", "document": "A", "metadata": {}},
        {"id": "B", "document": "B", "metadata": {}}
    ]

    bm25_results = [
        {"id": "B", "document": "B", "metadata": {}},
        {"id": "A", "document": "A", "metadata": {}}
    ]

    results = reciprocal_rank_fusion(
        [dense_results, bm25_results]
    )

    scores = [result["rrf_score"] for result in results]

    assert scores == sorted(scores, reverse=True)



def test_hybrid_retrieve():

    dense_results = [
        {"id": "A", "document": "Dense A", "metadata": {}},
        {"id": "B", "document": "Dense B", "metadata": {}}
    ]

    bm25_results = [
        {"id": "B", "document": "BM25 B", "metadata": {}},
        {"id": "C", "document": "BM25 C", "metadata": {}}
    ]

    # Mock BM25 retrieval
    class MockSparseRetriever:

        def search(self, query, top_k):
            return bm25_results

    # Mock dense retrieval
    def mock_dense_retriever(query, n_results, where,apply_reranking=True):
        assert apply_reranking is False
        return dense_results

    # Mock Cross-Encoder
    class MockReranker:

        def predict(self, query_document_pairs):
            scores = []

            for query, document in query_document_pairs:
                if document == "Dense A":
                    scores.append(0.9)
                elif document == "Dense B":
                    scores.append(0.1)
                elif document == "BM25 C":
                    scores.append(0.5)

            return scores

    results = hybrid_retrieve(
        query="test query",
        sparse_retriever=MockSparseRetriever(),
        dense_retriever=mock_dense_retriever,
        reranker=MockReranker(),
        top_k=2,
        where={"document_id": "test"}
    )

    assert len(results) == 2

    # Cross-Encoder should rank A above B
    assert results[0]["id"] == "A"

    # Check that RRF and Cross-Encoder scores are preserved
    assert all("rrf_score" in result for result in results)
    assert all("reranker_score" in result for result in results)

    assert results[0]["reranker_score"] == 0.9

