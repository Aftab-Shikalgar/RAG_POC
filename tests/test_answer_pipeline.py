import answer_pipeline


def test_answer_passes_after_one_correction(monkeypatch):

    # Simulate answer generation
    generated_answers = iter([
        "Incorrect answer",
        "Corrected answer"
    ])

    def mock_generate_answer(question, passages, correction_feedback=None):
        return next(generated_answers)

    # Simulate verification
    verification_results = iter([
        {
            "supported": False,
            "claims": [],
            "reason": "Unsupported claim found."
        },
        {
            "supported": True,
            "claims": [],
            "reason": "All claims are supported."
        }
    ])

    def mock_verify_answer(question, answer, passages):
        return next(verification_results)

    # Replace real functions with our mock functions
    monkeypatch.setattr(
        answer_pipeline,
        "generate_answer",
        mock_generate_answer
    )

    monkeypatch.setattr(
        answer_pipeline,
        "verify_answer",
        mock_verify_answer
    )

    # Execute the pipeline
    result = answer_pipeline.generate_verified_answer(
        question="How does semantic search work?",
        passages=["Semantic search compares embeddings."]
    )

    # Check expected behaviour
    assert result["status"] == "verified"
    assert result["answer"] == "Corrected answer"
    assert result["attempts"] == 2

def test_answer_fails_after_maximum_attempts(monkeypatch):

    # Always generate an unsupported answer
    def mock_generate_answer(question, passages, correction_feedback=None):
        return "Unsupported answer"

    # Always fail verification
    def mock_verify_answer(question, answer, passages):
        return {
            "supported": False,
            "claims": [],
            "reason": "Unsupported claims found."
        }

    monkeypatch.setattr(
        answer_pipeline,
        "generate_answer",
        mock_generate_answer
    )

    monkeypatch.setattr(
        answer_pipeline,
        "verify_answer",
        mock_verify_answer
    )

    result = answer_pipeline.generate_verified_answer(
        question="How does semantic search work?",
        passages=["Semantic search compares embeddings."]
    )

    assert result["status"] == "verification_failed"
    assert result["answer"] is None
    assert result["attempts"] == 4