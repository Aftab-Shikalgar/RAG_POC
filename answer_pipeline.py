from answer_generation import generate_answer
from answer_verification import verify_answer


# Configuration
MAX_CORRECTION_ATTEMPTS = 3


def generate_verified_answer(question, passages):
    """
    Generate an answer, verify it, and retry with feedback
    when verification fails.

    MAX_CORRECTION_ATTEMPTS counts revisions after the
    initial answer, not the initial generation itself.
    """

    correction_feedback = None

    # Initial generation + configurable correction attempts
    for attempt in range(MAX_CORRECTION_ATTEMPTS + 1):

        print(f"\n--- Generation Attempt {attempt + 1} ---")

        # Generate or revise the answer
        answer = generate_answer(
            question=question,
            passages=passages,
            correction_feedback=correction_feedback
        )

        print("\n--- Generated Answer ---")
        print(answer)

        # Verify the answer against the original evidence
        verification = verify_answer(
            question=question,
            answer=answer,
            passages=passages
        )

        print("\n--- Verification Result ---")
        print("Supported:", verification["supported"])
        print("Reason:", verification["reason"])

        print("\n--- Claim-Level Verification ---")
        for claim_result in verification["claims"]:
            print("\nClaim:", claim_result["claim"])
            print("Verdict:", claim_result["verdict"])
            print(
                "Supporting Passages:",
                claim_result["supporting_passages"]
            )
            print("Reason:", claim_result["reason"])

        # Accept only if the verifier approves
        if verification["supported"]:
            return {
                "answer": answer,
                "verification": verification,
                "status": "verified",
                "attempts": attempt + 1
            }

        # No more correction attempts available
        if attempt == MAX_CORRECTION_ATTEMPTS:
            break

        # Prepare feedback for the next generation attempt
        correction_feedback = verification

        print("\nVerification failed.")
        print("Preparing another answer revision...")

    # All attempts failed verification
    return {
        "answer": None,
        "verification": verification,
        "status": "verification_failed",
        "attempts": MAX_CORRECTION_ATTEMPTS + 1
    }

if __name__ == "__main__":

    question = "How does semantic search work?"

    passages = [
        (
            "Semantic search compares the embedding of a query "
            "with document embeddings to identify semantically "
            "similar documents."
        )
    ]

    result = generate_verified_answer(
        question=question,
        passages=passages
    )

    print("\n--- Final Pipeline Result ---")
    print("Status:", result["status"])
    print("Attempts:", result["attempts"])

    if result["status"] == "verified":
        print("\nAccepted Answer:")
        print(result["answer"])
    else:
        print("\nNo answer passed verification.")
        print("The generated answers failed the verification check.")