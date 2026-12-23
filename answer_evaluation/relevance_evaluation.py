import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types


# In this answer evaluation process first we will perform answer relevance and then answer correctness, so fine files accordingly

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"


def evaluate_answer_relevance(question, answer):

    prompt = f"""
    Evaluate how relevant the generated answer is to the user's question.

    Question:
    {question}

    Generated Answer:
    {answer}

    Evaluation criteria:

    1 - Completely irrelevant
    2 - Mostly irrelevant
    3 - Partially relevant
    4 - Mostly relevant
    5 - Directly and completely answers the question

    Evaluate only answer relevance.
    Do not evaluate factual correctness or faithfulness.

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
                    "score": {
                        "type": "INTEGER"
                    },
                    "reason": {
                        "type": "STRING"
                    }
                },
                "required": ["score", "reason"]
            }
        )
    )

    result = json.loads(response.text)

    if not isinstance(result["score"], int) or not 1 <= result["score"] <= 5:
        raise ValueError("Relevance score must be an integer between 1 and 5.")

    return result

if __name__ == "__main__":

    # Test 1: Relevant answer
    question = "What is a vector database?"

    answer = (
        "A vector database stores embeddings "
        "and supports similarity search."
    )

    result = evaluate_answer_relevance(question, answer)

    print("\n--- Relevant Answer Test ---")
    print("Score:", result["score"])
    print("Reason:", result["reason"])


    # Test 2: Irrelevant answer
    question = "What is a vector database?"

    answer = (
        "Python is a popular programming language "
        "used in data science and machine learning."
    )

    result = evaluate_answer_relevance(question, answer)

    print("\n--- Irrelevant Answer Test ---")
    print("Score:", result["score"])
    print("Reason:", result["reason"])