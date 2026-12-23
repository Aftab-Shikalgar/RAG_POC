
import semantic_search
from unittest.mock import Mock


# ==========================================
# TEST 1: Retrieval returns documents
# ==========================================

def test_retrieve_documents_returns_documents(monkeypatch):

    monkeypatch.setattr(
        semantic_search.model,
        "encode",
        lambda *args, **kwargs: Mock(
            tolist=lambda: [0.1, 0.2, 0.3]
        )
    )

    monkeypatch.setattr(
        semantic_search.collection,
        "query",
        lambda **kwargs: {
            "ids": [["chunk_1", "chunk_2"]],
            "documents": [[
                "RAG combines retrieval and generation.",
                "Semantic search compares embeddings."
            ]],
            "distances": [[0.4, 0.6]],
            "metadatas": [[
                {"source": "doc.txt"},
                {"source": "doc.txt"}
            ]]
        }
    )

    monkeypatch.setattr(
        semantic_search.reranker,
        "predict",
        lambda pairs: [0.9, 0.7]
    )

    results = semantic_search.retrieve_documents(
        query="Explain how RAG works.",
        n_results=5
    )

    assert isinstance(results, list)
    assert len(results) == 2

    for item in results:
        assert "id" in item
        assert "document" in item
        assert "similarity" in item
        assert "metadata" in item
        assert "reranker_score" in item


# ==========================================
# TEST 2: Similarity threshold filtering
# ==========================================

def test_retrieve_documents_respects_similarity_threshold(monkeypatch):

    monkeypatch.setattr(
        semantic_search,
        "SIMILARITY_THRESHOLD",
        1.1
    )

    monkeypatch.setattr(
        semantic_search.model,
        "encode",
        lambda *args, **kwargs: Mock(
            tolist=lambda: [0.1, 0.2, 0.3]
        )
    )

    monkeypatch.setattr(
        semantic_search.collection,
        "query",
        lambda **kwargs: {
            "ids": [["chunk_1"]],
            "documents": [["RAG combines retrieval and generation."]],
            "distances": [[0.4]],
            "metadatas": [[{"source": "doc.txt"}]]
        }
    )

    results = semantic_search.retrieve_documents(
        query="Explain RAG",
        n_results=5
    )

    assert results == []


# ==========================================
# TEST 3: Results sorted by reranker score
# ==========================================

def test_retrieve_documents_sorts_by_reranker_score(monkeypatch):

    monkeypatch.setattr(
        semantic_search.model,
        "encode",
        lambda *args, **kwargs: Mock(
            tolist=lambda: [0.1, 0.2, 0.3]
        )
    )

    monkeypatch.setattr(
        semantic_search.collection,
        "query",
        lambda **kwargs: {
            "ids": [["chunk_1", "chunk_2", "chunk_3"]],
            "documents": [[
                "First document.",
                "Second document.",
                "Third document."
            ]],
            "distances": [[0.2, 0.3, 0.4]],
            "metadatas": [[
                {"source": "doc.txt"},
                {"source": "doc.txt"},
                {"source": "doc.txt"}
            ]]
        }
    )

    monkeypatch.setattr(
        semantic_search.reranker,
        "predict",
        lambda pairs: [0.5, 0.9, 0.7]
    )

    results = semantic_search.retrieve_documents(
        query="Explain semantic search.",
        n_results=5
    )

    scores = [
        item["reranker_score"]
        for item in results
    ]

    assert scores == [0.9, 0.7, 0.5]


# ==========================================
# TEST 4: Empty evidence passages
# ==========================================

def test_evaluate_evidence_with_empty_passages():

    result = semantic_search.evaluate_evidence(
        question="What is RAG?",
        passages=[]
    )

    assert result["sufficient"] is False

    assert result["reason"] == (
        "No evidence passages were provided."
    )


# ==========================================
# TEST 5: Mocked Gemini evidence evaluation
# ==========================================

def test_evaluate_evidence_with_mocked_gemini(monkeypatch):

    mock_response = Mock()

    mock_response.text = """
    {
        "sufficient": true,
        "reason": "The supplied evidence answers the question."
    }
    """

    monkeypatch.setattr(
        semantic_search.gemini_client.models,
        "generate_content",
        lambda **kwargs: mock_response
    )

    result = semantic_search.evaluate_evidence(
        question="What does a vector database store?",
        passages=[
            "A vector database stores document embeddings "
            "and allows applications to retrieve similar "
            "documents efficiently."
        ]
    )

    assert isinstance(result, dict)
    assert result["sufficient"] is True
    assert isinstance(result["reason"], str)
    assert len(result["reason"]) > 0


# ==========================================
# TEST 6: Hybrid retrieval and evidence evaluation
# ==========================================

def test_check_retrieved_evidence_integration(monkeypatch):

    mock_documents = [
        {
            "id": "chunk_1",
            "document": "A vector database stores embeddings.",
            "similarity": 0.85,
            "reranker_score": 0.95,
            "metadata": {"source": "doc.txt"}
        }
    ]

    # Mock the updated Hybrid retrieval function
    def mock_hybrid_retrieve(
        query,
        sparse_retriever,
        dense_retriever,
        reranker,
        top_k,
        where=None
    ):
        assert query == "How does a vector database store embeddings?"
        assert sparse_retriever is None
        assert dense_retriever == semantic_search.retrieve_documents
        assert reranker == semantic_search.reranker
        assert top_k == 5

        return mock_documents

    monkeypatch.setattr(
        semantic_search,
        "hybrid_retrieve",
        mock_hybrid_retrieve
    )

    # Mock evidence evaluation
    mock_evidence_result = {
        "sufficient": True,
        "reason": "The retrieved evidence answers the question."
    }

    monkeypatch.setattr(
        semantic_search,
        "evaluate_evidence",
        lambda question, passages: mock_evidence_result
    )

    documents, evidence_result = (
        semantic_search.check_retrieved_evidence(
            query="How does a vector database store embeddings?",
            sparse_retriever=None,
            n_results=5
        )
    )

    assert documents == mock_documents

    assert evidence_result["sufficient"] is True

    assert evidence_result["reason"] == (
        "The retrieved evidence answers the question."
    )

    assert len(documents) == 1
    assert documents[0]["id"] == "chunk_1"
