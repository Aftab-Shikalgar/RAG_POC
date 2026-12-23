import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"


def evaluate_answer_correctness(question, reference_answer, generated_answer):

    prompt = f"""
    Evaluate the factual correctness of the generated answer
    by comparing it with the reference answer.

    Question:
    {question}

    Reference Answer:
    {reference_answer}

    Generated Answer:
    {generated_answer}

    Evaluation criteria:

    1 - Completely incorrect or contradicts the reference answer.
    2 - Mostly incorrect, with major factual errors.
    3 - Partially correct, but contains errors or missing important information.
    4 - Mostly correct, with minor omissions or inaccuracies.
    5 - Correct and consistent with the reference answer.

    Important instructions:
    - Evaluate factual correctness, not writing quality.
    - Accept semantically equivalent explanations.
    - Do not penalize different wording.
    - Consider important omissions when assigning the score.
    - Do not reward information that contradicts the reference answer.

    Return a score and a short explanation.
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "score": {"type": "INTEGER"},
                    "reason": {"type": "STRING"}
                },
                "required": ["score", "reason"]
            }
        )
    )

    result = json.loads(response.text)

    if not isinstance(result["score"], int) or not 1 <= result["score"] <= 5:
        raise ValueError("Correctness score must be an integer between 1 and 5.")

    return result

if __name__ == "__main__":

    question = "What does a vector database store?"

    reference_answer = (
        "A vector database stores document embeddings, "
        "text, unique IDs and metadata."
    )

    # Test 1: Correct answer
    generated_answer = (
        "A vector database stores embeddings, document text, "
        "unique identifiers and metadata."
    )

    result = evaluate_answer_correctness(
        question, reference_answer, generated_answer
    )

    print("\n--- Correct Answer Test ---")
    print("Score:", result["score"])
    print("Reason:", result["reason"])

    # Test 2: Incorrect answer
    generated_answer = (
        "A vector database stores images and videos "
        "as compressed files."
    )

    result = evaluate_answer_correctness(
        question, reference_answer, generated_answer
    )

    print("\n--- Incorrect Answer Test ---")
    print("Score:", result["score"])
    print("Reason:", result["reason"])