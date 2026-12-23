import os
import json
from dotenv import load_dotenv
from google import genai


# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found in environment variables."
    )

# Initialize Gemini client
gemini_client = genai.Client(api_key=api_key)


def verify_answer(question, answer, passages):
    """
    Check whether the factual claims in a generated answer
    are supported by the retrieved passages.
    """

    # No evidence means we cannot verify the answer
    if not passages:
        return {
            "supported": False,
            "claims": [],
            "reason": "No evidence passages were provided."
        }

    # Prepare evidence with passage numbers
    evidence_text = "\n\n".join(
        f"Passage {i + 1}:\n{passage}"
        for i, passage in enumerate(passages)
    )

    # Build the verification prompt
    prompt = f"""
    You are an evidence verification assistant.

    Your task is to verify the factual claims in a generated
    answer using ONLY the supplied evidence passages.

    User question:
    {question}

    Evidence passages:
    {evidence_text}

    Generated answer:
    {answer}

    Instructions:

    1. Identify the factual claims in the generated answer.
    2. Evaluate every claim against the supplied passages.
    3. Classify each claim as exactly one of:
    - supported
    - partially_supported
    - unsupported
    4. Mark a claim as supported only when the evidence
    adequately supports it.
    5. Do not use your own background knowledge to support claims.
    6. Do not assume a claim is supported merely because
    it sounds reasonable.
    7. If a claim has multiple parts and only some are supported,
    classify it as partially_supported.
    8. Explain each classification briefly.
    9. Identify the passage numbers that support each claim.
    10. If no passage supports a claim, return an empty list.
    11. Set the overall supported field to true only if every
        factual claim is classified as supported.
    12. If there are no factual claims, set supported to false
        and explain that verification is inconclusive.

    Return the result using the required JSON schema.
    """

    # Ask Gemini to evaluate the answer
    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "OBJECT",
                "properties": {
                    "supported": {
                        "type": "BOOLEAN"
                    },
                    "claims": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "claim": {
                                    "type": "STRING"
                                },
                                "verdict": {
                                    "type": "STRING",
                                    "enum": [
                                        "supported",
                                        "partially_supported",
                                        "unsupported"
                                    ]
                                },
                                "supporting_passages": {
                                    "type": "ARRAY",
                                    "items": {
                                        "type": "INTEGER"
                                    }
                                },
                                "reason": {
                                    "type": "STRING"
                                }
                            },
                            "required": [
                                "claim",
                                "verdict",
                                "supporting_passages",
                                "reason"
                            ]
                        }
                    },
                    "reason": {
                        "type": "STRING"
                    }
                },
                "required": [
                    "supported",
                    "claims",
                    "reason"
                ]
            }
        }
    )

    # Parse Gemini's JSON response
    result = json.loads(response.text)

    # Validate the response structure
    if not isinstance(result.get("supported"), bool):
        raise ValueError(
            "The 'supported' field must be a boolean."
        )

    if not isinstance(result.get("claims"), list):
        raise ValueError(
            "The 'claims' field must be a list."
        )

    if not isinstance(result.get("reason"), str):
        raise ValueError(
            "The 'reason' field must be a string."
        )

    return result


# Test the verifier independently
if __name__ == "__main__":

    question = "How does semantic search work?"

    passages = [
        (
            "Semantic search compares the embedding of a query "
            "with document embeddings to identify semantically "
            "similar documents."
        )
    ]

    answer = (
        "Semantic search compares query and document embeddings "
        "to identify relevant documents. It always uses cosine "
        "similarity and guarantees that the most relevant document "
        "will be retrieved."
    )

    result = verify_answer(
        question=question,
        answer=answer,
        passages=passages
    )

    print("\n--- Answer Verification Results ---")
    print(json.dumps(result, indent=4))