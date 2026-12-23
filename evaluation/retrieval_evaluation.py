
from evaluation.evaluation_dataset import evaluation_dataset
from semantic_search import retrieve_documents, reranker 
from ingestion.vector_store import collection
from sparse_retriever import SparseRetriever
from hybrid_retriever import hybrid_retrieve
from evaluation.evaluation_results import display_evaluation_results

RETRIEVAL_METHODS = ["dense", "bm25", "hybrid"]

WHERE_FILTER = {"document_id": "DOC_61a7cabf240b"}

TOP_K = 5

def precision_at_k(retrieved_doc_ids, relevant_doc_ids, k):  # k is for precision@k, top k 
    retrieved_at_k = retrieved_doc_ids[:k]

    if not retrieved_at_k:
        return 0.0

    relevant_retrieved = len(
        set(retrieved_at_k) & set(relevant_doc_ids)
    )

    return relevant_retrieved / len(retrieved_at_k)


def recall_at_k(retrieved_doc_ids, relevant_doc_ids, k):
    if not relevant_doc_ids:
        return 0.0

    retrieved_at_k = retrieved_doc_ids[:k]

    relevant_retrieved = len(
        set(retrieved_at_k) & set(relevant_doc_ids)
    )

    return relevant_retrieved / len(relevant_doc_ids)

def mrr_at_k(retrieved_doc_ids, relevant_doc_ids, k):

    retrieved_at_k = retrieved_doc_ids[:k]

    for rank, doc_id in enumerate(retrieved_at_k, start=1):

        if doc_id in relevant_doc_ids:
            return 1 / rank

    return 0.0


def hit_rate_at_k(retrieved_doc_ids, relevant_doc_ids, k):

    retrieved_at_k = retrieved_doc_ids[:k]

    return float(
        any(doc_id in relevant_doc_ids for doc_id in retrieved_at_k)
    )

def get_retrieval_results(question, method, sparse_retriever=None):

    if method == "dense":

        return retrieve_documents(
            question,
            n_results=TOP_K,
            where=WHERE_FILTER
        )

    elif method == "bm25":

        return sparse_retriever.search(
            question,
            top_k=TOP_K
        )

    elif method == "hybrid":

        return hybrid_retrieve(
            query=question,
            sparse_retriever=sparse_retriever,
            dense_retriever=retrieve_documents,
            reranker=reranker,
            top_k=TOP_K,
            where=WHERE_FILTER
        )

    else:
        raise ValueError(f"Unknown retrieval method: {method}")

if __name__ == "__main__":

    print("\n================================ DENSE vs BM25 vs HYBRID EVALUATION =============================")
    print("\n --------------With actual evaluation data, but with different k's and proper results-----------------")

    k_values = [1, 3, 5]

    # Initialize BM25 once
    sparse_retriever = SparseRetriever(collection)

    sparse_retriever.build_index(where=WHERE_FILTER)

    evaluation_results = {}

    for method in RETRIEVAL_METHODS:

        print(f"\n========== {method.upper()} RESULTS ==========")

        evaluation_results = {}

        for k in k_values:

            precision_scores = []
            recall_scores = []
            mrr_scores = []
            hit_rate_scores = []

            for item in evaluation_dataset:

                question = item["question"]
                relevant_doc_ids = item["relevant_doc_ids"]

                results = get_retrieval_results(
                    question,
                    method,
                    sparse_retriever
                )

                retrieved_doc_ids = [
                    result["id"] for result in results
                ]

                # Diagnostic output at K=3
                # if k == 3:

                #     relevant_found = (
                #         set(retrieved_doc_ids[:3]) &
                #         set(relevant_doc_ids)
                #     )

                #     missed = (
                #         set(relevant_doc_ids) -
                #         relevant_found
                #     )

                #     print("\nQuestion:", question)
                #     print("Expected:", relevant_doc_ids)
                #     print("Retrieved (top 5):")

                #     for result in results:

                #         if method == "dense":
                #             print(
                #                 result["id"],
                #                 "| Similarity:", round(result["similarity"], 4),
                #                 "| Reranker:", round(result["reranker_score"], 4)
                #             )

                #         elif method == "bm25":
                #             print(
                #                 result["id"],
                #                 "| BM25 Score:", round(result["bm25_score"], 4)
                #             )

                #     print("Relevant found:", list(relevant_found))
                #     print("Relevant missed:", list(missed))

                precision_scores.append(
                    precision_at_k(retrieved_doc_ids, relevant_doc_ids, k)
                )

                recall_scores.append(
                    recall_at_k(retrieved_doc_ids, relevant_doc_ids, k)
                )

                mrr_scores.append(
                    mrr_at_k(retrieved_doc_ids, relevant_doc_ids, k)
                )

                hit_rate_scores.append(
                    hit_rate_at_k(retrieved_doc_ids, relevant_doc_ids, k)
                )

            evaluation_results[k] = {
                "precision": sum(precision_scores) / len(precision_scores),
                "recall": sum(recall_scores) / len(recall_scores),
                "mrr": sum(mrr_scores) / len(mrr_scores),
                "hit_rate": sum(hit_rate_scores) / len(hit_rate_scores)
            }

        display_evaluation_results(evaluation_results)
