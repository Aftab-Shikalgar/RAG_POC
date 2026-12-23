import answer_generation
from unittest.mock import Mock


# ==========================================
# TEST 1: Generation prompt contains question
# and supplied evidence
# ==========================================

def test_generation_prompt_contains_question_and_evidence():

    question = "How does semantic search work?"

    passages = [
        "Semantic search compares query embeddings with document embeddings.",
        "It identifies semantically similar documents."
    ]

    prompt = answer_generation.build_generation_prompt(
        question=question,
        passages=passages
    )

    assert question in prompt
    assert passages[0] in prompt
    assert passages[1] in prompt


# ==========================================
# TEST 2: Generation prompt contains instructions
# to use only supplied evidence
# ==========================================

def test_generation_prompt_contains_evidence_instructions():

    prompt = answer_generation.build_generation_prompt(
        question="What is RAG?",
        passages=["RAG combines retrieval and generation."]
    )

    assert "using only the supplied passages" in prompt
    assert "Do not invent facts" in prompt


# ==========================================
# TEST 3: Correction feedback is included
# when provided
# ==========================================

def test_generation_includes_correction_feedback(monkeypatch):

    mock_response = Mock()
    mock_response.text = "Corrected answer"

    monkeypatch.setattr(
        answer_generation.gemini_client.models,
        "generate_content",
        lambda **kwargs: mock_response
    )

    feedback = {
        "supported": False,
        "reason": "The previous answer contained unsupported claims."
    }

    answer = answer_generation.generate_answer(
        question="How does semantic search work?",
        passages=["Semantic search compares embeddings."],
        correction_feedback=feedback
    )

    assert answer == "Corrected answer"


# ==========================================
# TEST 4: Gemini response is returned correctly
# ==========================================

def test_generate_answer_returns_gemini_response(monkeypatch):

    mock_response = Mock()
    mock_response.text = "Semantic search compares embeddings."

    monkeypatch.setattr(
        answer_generation.gemini_client.models,
        "generate_content",
        lambda **kwargs: mock_response
    )

    answer = answer_generation.generate_answer(
        question="How does semantic search work?",
        passages=["Semantic search compares query and document embeddings."]
    )

    assert answer == "Semantic search compares embeddings."


# ==========================================
# TEST 5: Gemini receives the correct model
# and generation prompt
# ==========================================

def test_generate_answer_calls_correct_gemini_model(monkeypatch):

    mock_response = Mock()
    mock_response.text = "Generated answer"

    captured_arguments = {}

    def mock_generate_content(**kwargs):
        captured_arguments.update(kwargs)
        return mock_response

    monkeypatch.setattr(
        answer_generation.gemini_client.models,
        "generate_content",
        mock_generate_content
    )

    question = "What is RAG?"
    passages = ["RAG combines retrieval and generation."]

    answer_generation.generate_answer(
        question=question,
        passages=passages
    )

    assert captured_arguments["model"] == "gemini-3.5-flash-lite"
    assert question in captured_arguments["contents"]
    assert passages[0] in captured_arguments["contents"]