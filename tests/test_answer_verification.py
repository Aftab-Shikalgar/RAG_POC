import json
import pytest
from unittest.mock import Mock

import answer_verification


# ==========================================
# TEST 1: Verification rejects empty evidence
# ==========================================

def test_verification_fails_with_empty_evidence():

    result = answer_verification.verify_answer(
        question="What is RAG?",
        answer="RAG is Retrieval-Augmented Generation.",
        passages=[]
    )

    assert result["supported"] is False
    assert result["claims"] == []
    assert result["reason"] == "No evidence passages were provided."


# ==========================================
# TEST 2: Verification accepts a supported answer
# ==========================================

def test_verification_accepts_supported_answer(monkeypatch):

    mock_response = Mock()
    mock_response.text = json.dumps({
        "supported": True,
        "claims": [
            {
                "claim": "Semantic search compares embeddings.",
                "verdict": "supported",
                "supporting_passages": [1],
                "reason": "Directly supported by passage 1."
            }
        ],
        "reason": "All claims are supported."
    })

    monkeypatch.setattr(
        answer_verification.gemini_client.models,
        "generate_content",
        lambda **kwargs: mock_response
    )

    result = answer_verification.verify_answer(
        question="How does semantic search work?",
        answer="Semantic search compares embeddings.",
        passages=["Semantic search compares query and document embeddings."]
    )

    assert result["supported"] is True
    assert result["claims"][0]["verdict"] == "supported"


# ==========================================
# TEST 3: Verification rejects unsupported claims
# ==========================================

def test_verification_rejects_unsupported_claim(monkeypatch):

    mock_response = Mock()
    mock_response.text = json.dumps({
        "supported": False,
        "claims": [
            {
                "claim": "Semantic search guarantees 100% accuracy.",
                "verdict": "unsupported",
                "supporting_passages": [],
                "reason": "The passage does not mention accuracy guarantees."
            }
        ],
        "reason": "An unsupported claim was found."
    })

    monkeypatch.setattr(
        answer_verification.gemini_client.models,
        "generate_content",
        lambda **kwargs: mock_response
    )

    result = answer_verification.verify_answer(
        question="How does semantic search work?",
        answer="Semantic search guarantees 100% accuracy.",
        passages=["Semantic search compares query and document embeddings."]
    )

    assert result["supported"] is False
    assert result["claims"][0]["verdict"] == "unsupported"
    assert result["claims"][0]["supporting_passages"] == []


# ==========================================
# TEST 4: Verification handles partially supported claims
# ==========================================

def test_verification_detects_partially_supported_claim(monkeypatch):

    mock_response = Mock()
    mock_response.text = json.dumps({
        "supported": False,
        "claims": [
            {
                "claim": "Semantic search compares embeddings and guarantees perfect results.",
                "verdict": "partially_supported",
                "supporting_passages": [1],
                "reason": "Embedding comparison is supported, but perfect results are not."
            }
        ],
        "reason": "A partially supported claim was found."
    })

    monkeypatch.setattr(
        answer_verification.gemini_client.models,
        "generate_content",
        lambda **kwargs: mock_response
    )

    result = answer_verification.verify_answer(
        question="How does semantic search work?",
        answer="Semantic search compares embeddings and guarantees perfect results.",
        passages=["Semantic search compares query and document embeddings."]
    )

    assert result["supported"] is False
    assert result["claims"][0]["verdict"] == "partially_supported"


# ==========================================
# TEST 5: Verification rejects invalid top-level response
# ==========================================

def test_verification_rejects_invalid_supported_field(monkeypatch):

    mock_response = Mock()
    mock_response.text = json.dumps({
        "supported": "yes",
        "claims": [],
        "reason": "All claims are supported."
    })

    monkeypatch.setattr(
        answer_verification.gemini_client.models,
        "generate_content",
        lambda **kwargs: mock_response
    )

    with pytest.raises(ValueError):
        answer_verification.verify_answer(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            passages=["RAG combines retrieval and generation."]
        )


# ==========================================
# TEST 6: Verification rejects invalid JSON
# ==========================================

def test_verification_rejects_invalid_json(monkeypatch):

    mock_response = Mock()
    mock_response.text = "This is not valid JSON"

    monkeypatch.setattr(
        answer_verification.gemini_client.models,
        "generate_content",
        lambda **kwargs: mock_response
    )

    with pytest.raises(json.JSONDecodeError):
        answer_verification.verify_answer(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            passages=["RAG combines retrieval and generation."]
        )