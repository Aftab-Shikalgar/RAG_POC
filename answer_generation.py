import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in environment variables.")

gemini_client = genai.Client(api_key=api_key)

def build_generation_prompt(question, passages):
    context = "\n\n".join(
        f"Passage {i + 1}:\n{passage}"
        for i, passage in enumerate(passages)
    )

    prompt = f"""
    You are an assistant that answers questions using retrieved evidence.

    Instructions:
    1. Answer the question using only the supplied passages.
    2. Do not invent facts or add unsupported information.
    3. If the passages do not contain enough information, clearly state what is missing.
    4. Write a clear and direct answer.

    Retrieved Evidence:
    {context}

    User Question:
    {question}

    Answer:
    """
    return prompt

def generate_answer(question, passages, correction_feedback=None):

    # TEST ONLY: Deliberately return an unsupported answer
    # on the first attempt.
    # if correction_feedback is None:
    #     return (
    #         "RAG uses document embeddings and vector databases. "
    #         "It guarantees 100% retrieval accuracy and always "
    #         "eliminates hallucinations."
    #     )

    prompt = build_generation_prompt(question, passages)

    if correction_feedback:
        prompt += f"""

        Previous answer verification failed.

        Verification feedback:
        {correction_feedback}

        Instructions for this revision:
        1. Correct the issues identified by the verifier.
        2. Use only the supplied evidence passages.
        3. Do not repeat claims that the evidence does not support.
        4. If the evidence cannot answer part of the question,
        clearly state that the information is unavailable.
        5. Do not invent information to make the answer complete.
        """

    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text

if __name__ == "__main__":

    question = "How does semantic search work?"

    passages = [
        "Semantic search compares the embedding of a query "
        "with document embeddings to identify semantically "
        "similar documents."
    ]

    answer = generate_answer(question, passages)

    print("\nGenerated Answer:")
    print(answer)