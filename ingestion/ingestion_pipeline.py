
from typing import List, Dict, Any

from ingestion.document_loader import load_document
from ingestion.text_preprocessor import preprocess_text
from ingestion.text_chunker import chunk_document
from ingestion.metadata_manager import (
    generate_document_id,
    assign_chunk_metadata
)


def ingest_document(file_path: str) -> List[Dict[str, Any]]:
    """
    Complete document ingestion pipeline.

    1. Load document
    2. Preprocess extracted text
    3. Generate chunks
    4. Assign metadata
    5. Return all chunk records
    """

    # Step 1: Load the document
    document_records = load_document(file_path)

    # Generate ONE ID for the entire uploaded document
    document_id = generate_document_id(file_path)

    all_chunk_records = []

    # Process each extracted record (PDF page or TXT file)
    for record in document_records:

        # Step 2: Preprocess text
        cleaned_text = preprocess_text(record["text"])

        if not cleaned_text:
            continue

        # Step 3: Generate chunks
        chunks = chunk_document(cleaned_text)

        # Step 4: Assign metadata to each chunk
        chunk_records = assign_chunk_metadata(
            chunks=chunks,
            source_metadata=record["metadata"],
            document_id=document_id
        )

        # Step 5: Collect all generated chunks
        all_chunk_records.extend(chunk_records)

    return all_chunk_records


if __name__ == "__main__":

    file_path = "C://Users/aftab/downloads/referednce format.pdf"

    records = ingest_document(file_path)

    print("\n========== INGESTION RESULTS ==========")

    print("Total chunks generated:", len(records))

    for record in records:

        print("\nChunk ID:", record["chunk_id"])
        print("Metadata:", record["metadata"])
        print("Text:", record["text"][:150])
        print("-" * 60)
