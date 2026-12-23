# current pipeline return this, before storing
#{
#     "chunk_id": "DOC_123_P0001_C0001",
#     "text": "RAG retrieves relevant documents...",
#     "metadata": {
#         "source": "reference.pdf",
#         "file_type": "pdf",
#         "page": 1,
#         "document_id": "DOC_123",
#         "chunk_id": "DOC_123_P0001_C0001"
#     },
#     "embedding": [0.12, 0.45, ...]
# }

import chromadb

# Initialize persistent ChromaDB client
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Get existing collection or create it
collection = client.get_or_create_collection(
    name="rag_documents"
)

def store_embeddings(embedded_chunks):

    collection.upsert(
        ids=[
            chunk["chunk_id"]
            for chunk in embedded_chunks
        ],

        documents=[
            chunk["text"]
            for chunk in embedded_chunks
        ],

        embeddings=[
            chunk["embedding"]
            for chunk in embedded_chunks
        ],

        metadatas=[
            chunk["metadata"]
            for chunk in embedded_chunks
        ]
    )

    print(f"Successfully stored {len(embedded_chunks)} chunks.")

# if I upload new file with same same, this will delete its old chunks from chromadb and will add newer ones
# 1 - Same filename + same document ID → keep existing chunks; let upsert() handle updates.
# 2 - Same filename + different document ID → delete old chunks before storing the new version.
# 3 - New filename → nothing to delete
def delete_previous_document(source, new_document_id):

    existing_records = collection.get(
        where={"source": source},
        include=["metadatas"]
    )

    old_chunk_ids = [
        chunk_id
        for chunk_id, metadata in zip(
            existing_records["ids"],
            existing_records["metadatas"]
        )
        if metadata["document_id"] != new_document_id
    ]

    if not old_chunk_ids:
        return

    collection.delete(ids=old_chunk_ids)

    print(f"Deleted {len(old_chunk_ids)} previous chunks.")


# adding this one function after few testing cased below to make it short
def ingest_and_store(file_path):

    # Step 1: Load, preprocess, chunk and assign metadata
    from ingestion.ingestion_pipeline import ingest_document

    chunks = ingest_document(file_path)

    if not chunks:
        print(
            "Document ingestion stopped: No extractable text or "
            "chunks were generated. The document may be empty, "
            "scanned, or contain unsupported content."
        )
        return

    # Step 2: Generate embeddings
    from ingestion.embedding_generator import generate_embeddings

    embedded_chunks = generate_embeddings(chunks)

    # Step 3: Identify the document
    source = embedded_chunks[0]["metadata"]["source"]
    document_id = embedded_chunks[0]["metadata"]["document_id"]

    # Step 4: Store the new version first
    store_embeddings(embedded_chunks)

    # Step 5: Remove previous version, if one exists
    delete_previous_document(source, document_id)

    # Why store first and delete later, reverse makes sense, but we want to preserve data (even though it is duplicated) in case of 
    # failure. e.g. we run delete_previous_document and some error occurs, then store_embeddings will never call again, so data loss

    print("Document ingestion completed successfully.")
    print("Total chunks stored:", len(embedded_chunks))


if __name__ == "__main__":

    from ingestion.ingestion_pipeline import ingest_document
    from ingestion.embedding_generator import generate_embeddings

    chunks = ingest_document("C://Users/aftab/downloads/referednce format.pdf")

    embedded_chunks = generate_embeddings(chunks)

    # store_embeddings(embedded_chunks)

    print("Total records in vector DB:", collection.count())

    # ===================================================================
    # Retrieve records belonging to our newly ingested PDF
    # ===================================================================
    results = collection.get(
        where={
            "source": "referednce format.pdf"
        },
        include=["documents", "metadatas"]
    )

    print("Retrieved records:", len(results["ids"]))

    for index in range(len(results["ids"])):

        print("\nChunk ID:", results["ids"][index])
        print("Text:", results["documents"][index][:100])
        print("Metadata:", results["metadatas"][index])


    # ====================================================================
    # Deleting demo records that we defined as array in semantic_search.py
    # ====================================================================
    # demo_ids = [
    #     f"doc_{i}" for i in range(10)
    # ]

    # collection.delete(ids=demo_ids)

    # print("Remaining records:", collection.count())

    # ============================================================
    # After creating ingest_and_store function
    # ============================================================

    file_path = "C://Users/aftab/downloads/referednce format.pdf"

    ingest_and_store(file_path)     

    print("Total records in vector DB:", collection.count())