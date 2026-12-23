from typing import List, Dict, Any
import hashlib


def generate_document_id(file_path):
    sha256_hash = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256_hash.update(chunk)

    return f"DOC_{sha256_hash.hexdigest()[:12]}"


def assign_chunk_metadata(
    chunks: List[str],
    source_metadata: Dict[str, Any],
    document_id: str
) -> List[Dict[str, Any]]:
    """
    Attach source metadata and unique IDs to each chunk.

    Each chunk retains the metadata of its original
    document or PDF page.
    """

    chunk_records = []

    for index, chunk in enumerate(chunks, start=1):

        # Include the original PDF page in the ID
        # to avoid duplicate IDs across different pages.

        page_number = source_metadata.get("page")

        if page_number is not None:
            chunk_id = (
                f"{document_id}_P{page_number:04d}"
                f"_C{index:04d}"
            )
        else:
            chunk_id = f"{document_id}_C{index:04d}"

        metadata = source_metadata.copy()

        metadata.update({
            "document_id": document_id,
            "chunk_id": chunk_id
        })

        chunk_records.append({
            "chunk_id": chunk_id,
            "text": chunk,
            "metadata": metadata
        })

    return chunk_records


if __name__ == "__main__":

    # Simulate chunks generated from PDF page 5

    sample_chunks = [
        "Machine learning is a branch of AI.",
        "It enables systems to learn from data.",
        "Models improve through experience."
    ]

    source_metadata = {
        "source": "Machine_Learning.pdf",
        "file_type": "pdf",
        "page": 5
    }

    document_id = generate_document_id("C://Users/aftab/downloads/referednce format.pdf")   # just passing anything here to test

    records = assign_chunk_metadata(
        sample_chunks,
        source_metadata,
        document_id
    )

    for record in records:
        print("\nChunk ID:", record["chunk_id"])
        print("Text:", record["text"])
        print("Metadata:", record["metadata"])
        print("-" * 50)

    # Basic validation

    assert len(records) == 3

    assert len({
        record["chunk_id"] for record in records
    }) == 3

    assert all(
        record["metadata"]["document_id"] == document_id
        for record in records
    )

    assert all(
        record["metadata"]["page"] == 5
        for record in records
    )

    print("\nAll metadata tests passed!")

