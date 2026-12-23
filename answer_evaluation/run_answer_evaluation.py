from answer_evaluation.relevance_dataset import relevance_dataset
from answer_evaluation.relevance_evaluation import evaluate_answer_relevance
from answer_evaluation.correctness_evaluation import evaluate_answer_correctness
from semantic_search import retrieve_documents
from semantic_search import reranker
from ingestion.vector_store import collection
from sparse_retriever import SparseRetriever
from hybrid_retriever import hybrid_retrieve
from answer_pipeline import generate_verified_answer
import time


# we first have to create answer by replicating our pipeline first, then we will use evaluate_answer_relevance() further

def generate_evaluation_answers():

    evaluation_answers = []
    failed_questions = 0

    # Build BM25 index once
    sparse_retriever = SparseRetriever(collection)
    sparse_retriever.build_index()

    for index, item in enumerate(relevance_dataset, start=1):

        question = item["question"]

        print(f"\n{'=' * 55}")
        print(f"Question {index}: {question}")

        # # Step 1: Retrieve documents
        # retrieved_documents = retrieve_documents(
        #     query=question,
        #     n_results=5
        # )

        # Step 1: Hybrid retrieval
        retrieved_documents = hybrid_retrieve(
            query=question,
            sparse_retriever=sparse_retriever,
            dense_retriever=retrieve_documents,
            reranker=reranker,
            top_k=5
        )

        passages = [
            document["document"]
            for document in retrieved_documents
        ]

        if not passages:
            print("No documents retrieved. Skipping question.")
            failed_questions += 1
            continue

        # Step 2: Generate and verify answer
        result = generate_verified_answer(
            question=question,
            passages=passages
        )

        if result["status"] != "verified":
            print("Answer verification failed. Skipping question.")
            failed_questions += 1
            continue

        evaluation_answers.append({
            "question": question,
            "reference_answer": item["reference_answer"],   # only answer correctness going to refer reference answers 
            "generated_answer": result["answer"]
        })

    print("\n========== ANSWER GENERATION SUMMARY ==========")
    print("Successfully generated:", len(evaluation_answers))
    print("Failed / Skipped:", failed_questions)

    return evaluation_answers

def run_relevance_evaluation(evaluation_answers):

    relevance_scores = []

    print("\n========== ANSWER RELEVANCE EVALUATION ==========")

    for index, item in enumerate(evaluation_answers, start=1):

        print(f"\n--- Question {index} ---")
        print(item["question"])

        result = evaluate_answer_relevance(
            question=item["question"],
            answer=item["generated_answer"]
        )

        score = result["score"]
        relevance_scores.append(score)

        print("Relevance Score:", score)
        print("Reason:", result["reason"])

    if relevance_scores:
        average_score = sum(relevance_scores) / len(relevance_scores)

        print("\n========== RELEVANCE SUMMARY ==========")
        print(f"Average Relevance Score: {average_score:.2f}/5")
        print(f"Successfully Evaluated: {len(relevance_scores)}")

def run_correctness_evaluation(evaluation_answers):

    correctness_scores = []

    print("\n========== ANSWER CORRECTNESS EVALUATION ==========")

    for index, item in enumerate(evaluation_answers, start=1):

        print(f"\n--- Question {index} ---")
        print(item["question"])

        result = evaluate_answer_correctness(
            question=item["question"],
            reference_answer=item["reference_answer"],
            generated_answer=item["generated_answer"]
        )

        score = result["score"]
        correctness_scores.append(score)

        print("Correctness Score:", score)
        print("Reason:", result["reason"])

    if correctness_scores:
        average_score = sum(correctness_scores) / len(correctness_scores)

        print("\n========== CORRECTNESS SUMMARY ==========")
        print(f"Average Correctness Score: {average_score:.2f}/5")
        print(f"Successfully Evaluated: {len(correctness_scores)}")


if __name__ == "__main__":

     # Step 1: Generate verified answers once
    evaluation_answers = generate_evaluation_answers()

    # Step 2: Wait before relevance evaluation
    print("\nWaiting 60 seconds for API quota recovery...")
    time.sleep(60)

    # Step 3: Evaluate answer relevance
    run_relevance_evaluation(evaluation_answers)

    # Step 4: Wait before correctness evaluation
    print("\nWaiting 60 seconds for API quota recovery...")
    time.sleep(60)

    # Step 5: Evaluate answer correctness
    run_correctness_evaluation(evaluation_answers)