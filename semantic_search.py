from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
import os
import json
from dotenv import load_dotenv
from google import genai
from answer_pipeline import generate_verified_answer
from ingestion.vector_store import collection
from sparse_retriever import SparseRetriever
from hybrid_retriever import hybrid_retrieve

# We are creating this client for evidence sufficiency check further
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError(
        "Missing API key. Please add GEMINI_API_KEY to your .env file."
    )
gemini_client = genai.Client(api_key=api_key)

# Also we will need a evidence calculation method
def evaluate_evidence(question, passages):
    """
    Evaluate whether the retrieved passages collectively provide
    enough evidence to answer the user's question.
    """

    if not passages:
        return {
            "sufficient": False,
            "reason": "No evidence passages were provided."
        }

    evidence_text = "\n\n".join(
        f"Passage {i + 1}: {passage}"
        for i, passage in enumerate(passages)
    )

    prompt = f"""
    User question:
    {question}

    Retrieved evidence:
    {evidence_text}

    Evaluate whether the retrieved evidence collectively contains
    enough information to answer the user's question.

    Rules:
    1. Judge the evidence, not your own background knowledge.
    2. Semantic similarity to the question does not prove sufficiency.
    3. Mark sufficient=true only when the passages support an answer
       to the specific question.
    4. If essential information is missing, mark sufficient=false.
    5. If the passages contain unresolved contradictions, mark
       sufficient=false.
    6. Do not invent facts to fill gaps.
    7. Explain your decision briefly in the reason field.
    """

    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "OBJECT",
                "properties": {
                    "sufficient": {
                        "type": "BOOLEAN"
                    },
                    "reason": {
                        "type": "STRING"
                    }
                },
                "required": ["sufficient", "reason"]
            }
        }
    )

    evaluation = json.loads(response.text)

    if not isinstance(evaluation.get("sufficient"), bool):
        raise ValueError(
            "Evidence evaluation must contain a boolean 'sufficient' field."
        )

    if not isinstance(evaluation.get("reason"), str):
        raise ValueError(
            "Evidence evaluation must contain a string 'reason' field."
        )

    return evaluation

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# =====================================
# Cross-Encoder Reranking
# =====================================

# Load the pretrained reranker model
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Similarity threshold filtering
SIMILARITY_THRESHOLD = 0.2

# Function for adaptive retrieval
def retrieve_documents(query, n_results=2, where=None,apply_reranking=True):  
    # where is not used in main flow, it is used in testing part to fetch particulat test doc
    """
    Retrieve documents from ChromaDB, filter by cosine
    similarity threshold, and rerank the remaining candidates.
    """

    # 1. Generate the query embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    # 2. Retrieve candidates from ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=n_results,
        where=where   # This will work only for test part, it will have no effect in main flow
    )

    # This is for overall debugging
    # print("\n---Direct chromadb results before any filtering or reranking---")
    # for i, document in enumerate(results["documents"][0]):
    #     distance = results["distances"][0][i]
    #     metadata = results["metadatas"][0][i]
    #     cosine_similarity = 1 - (distance / 2)
    #     print(f"\n--- Result {i+1} ---")
    #     print("Document:", document)
    #     print("Cosine Similarity:", round(cosine_similarity, 4))
    #     print("Metadata:", metadata)
    #     print("-------------------------------------------------------")


    # 3. Filter candidates by cosine similarity
    filtered_results = []

    for i, document in enumerate(results["documents"][0]):
        document_id = results["ids"][0][i]
        distance = results["distances"][0][i]
        metadata = results["metadatas"][0][i]

        cosine_similarity = 1 - (distance / 2)

        if cosine_similarity >= SIMILARITY_THRESHOLD:
            filtered_results.append({
                "id": document_id,
                "document": document,
                "similarity": cosine_similarity,
                "metadata": metadata
            })

    # 4. Stop if no candidates survive filtering
    if not filtered_results:
        return []

    # Skip reranking when candidates will be combined with BM25
    if not apply_reranking:
        return filtered_results

    # 5. Rerank the filtered candidates
    query_document_pairs = [
        (query, item["document"])
        for item in filtered_results
    ]

    reranker_scores = reranker.predict(query_document_pairs)

    # 6. Attach reranker scores and sort by relevance
    for item, score in zip(filtered_results, reranker_scores):
        item["reranker_score"] = float(score)

    ranked_results = sorted(
        filtered_results,
        key=lambda item: item["reranker_score"],
        reverse=True
    )

    # selected_results = ranked_results[:top_k]

    return ranked_results
    # return selected_results


# Method to check if evidence is sufficient
def check_retrieved_evidence(query, sparse_retriever, n_results=2):
    """
    Retrieve documents and evaluate whether they provide
    sufficient evidence to answer the query.
    """

    # 1. Retrieve, filter, and rerank documents
    # retrieved_documents = retrieve_documents(
    #     query,
    #     n_results=n_results
    # )

    # 1. Hybrid retrieval: Dense + BM25 + RRF + Cross-Encoder(reranker)
    retrieved_documents = hybrid_retrieve(
        query=query,
        sparse_retriever=sparse_retriever,
        dense_retriever=retrieve_documents,
        reranker=reranker,
        top_k=n_results
    )

    # 2. Extract document text
    selected_passages = [
        item["document"]
        for item in retrieved_documents
    ]

    # 3. Evaluate evidence sufficiency
    evidence_result = evaluate_evidence(
        question=query,
        passages=selected_passages
    )

    # 4. Return both the retrieved documents and evaluation
    return retrieved_documents, evidence_result

def run_rag_pipeline(query):

    # Initialize BM25 once for the main RAG pipeline
    sparse_retriever = SparseRetriever(collection)
    sparse_retriever.build_index()

    # ============================================
    # ADAPTIVE RETRIEVAL
    # ============================================

    print(f"\n--- Adaptive retrieval using loop now ---")

    evidence_was_sufficient = False

    retrieval_schedule = [2, 5, 10, 20]

    for attempt, n_results in enumerate(retrieval_schedule, start=1):

        print(f"\n--- Attempt {attempt} ---")
        print(f"Candidate pool size: {n_results}")

        retrieved_documents, evidence_result = check_retrieved_evidence(
            query=query,
            sparse_retriever=sparse_retriever,
            n_results=n_results
        )

        print(f"Documents surviving retrieval and filtering: {len(retrieved_documents)}")
        print(f"Evidence sufficient: {evidence_result['sufficient']}")
        print(f"Reason: {evidence_result['reason']}")
        
        if not retrieved_documents:
            print("No relevant documents found. Trying a larger candidate pool.")

        # if retrieved_documents:
        #     for rank, r in enumerate(retrieved_documents, start=1):
        #         print(f"\n--- Result {rank} ---")
        #         print("Document:", r["document"])
        #         print("Cosine Similarity:", round(r["similarity"], 4))
        #         print("Reranker Score:", round(r["reranker_score"], 4))
        #         print("Metadata:", r["metadata"])
        # else:
            # print("No similar condidates found")

        if evidence_result["sufficient"]:
            evidence_was_sufficient = True
            print("\nSufficient evidence found. Stopping retrieval. Generating answer")

            passages = [
                item["document"]
                for item in retrieved_documents
            ]

            result = generate_verified_answer(
                question=query,
                passages=passages
            )

            print("\n--- Final Pipeline Status ---")
            print("Status:", result["status"])
            print("Attempts:", result["attempts"])

            if result["status"] == "verified":
                print("\n--- Accepted Answer ---")
                print(result["answer"])
                break
            else:
                print("\nNo answer passed verification.")
                print("Last verification reason:")
                print(result["verification"]["reason"])

                # if generated ans verificaion failed, gather more evidence again
                print("\nAnswer verification failed. Retrying with more retrieved evidence.")
                print("\nTrying retrieval with a larger candidate pool...")
                continue

    else:
        if evidence_was_sufficient:
            print("\nRetrieval attempts exhausted.")
            print("Evidence was sufficient, but no answer passed verification.")
        else:
            print("\nMaximum retrieval attempts reached.")
            print("Could not find sufficient evidence to answer the question.")


if __name__ == "__main__":

    query = """
    Explain how a RAG system works, covering document embedding generation,
    vector database storage, semantic similarity search, Cross-Encoder
    reranking, and evidence sufficiency evaluation.
    """
    
    run_rag_pipeline(query)