from sentence_transformers import SentenceTransformer

# Load the embedding model once
model = SentenceTransformer("all-MiniLM-L6-v2")

def generate_embeddings(chunk_records):

    if not chunk_records:
        return []

    # Extract text from all chunk records
    chunk_texts = [
        chunk["text"] for chunk in chunk_records
    ]

    # Generate normalized embeddings
    embeddings = model.encode(
        chunk_texts,
        normalize_embeddings=True
    )

    # Attach embeddings to their respective chunk records
    for index, chunk in enumerate(chunk_records):
        chunk["embedding"] = embeddings[index].tolist()

    return chunk_records

if __name__ == "__main__":

    from ingestion.ingestion_pipeline import ingest_document

    chunks = ingest_document("C://Users/aftab/downloads/referednce format.pdf")

    embedded_chunks = generate_embeddings(chunks)

    print("Total chunks:", len(embedded_chunks))
    print("Embedding dimensions:", len(embedded_chunks[0]["embedding"]))
    print("Chunk ID:", embedded_chunks[0]["chunk_id"])
    print("Metadata:", embedded_chunks[0]["metadata"])      