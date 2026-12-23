
from ingestion.vector_store import collection


def inspect_chunks():

    results = collection.get(
        # where={"document_id": "DOC_61a7cabf240b"},
        include=["documents", "metadatas"]
    )

    print("\n========== STORED CHUNKS ==========")

    for index, (chunk_id, document, metadata) in enumerate(
        zip(
            results["ids"],
            results["documents"],
            results["metadatas"]
        ),
        start=1
    ):

        print(f"\n{'=' * 70}")
        print(f"CHUNK NUMBER: {index}")
        print(f"CHUNK ID: {chunk_id}")
        print(f"SOURCE: {metadata.get('source')}")
        print(f"PAGE: {metadata.get('page', 'N/A')}")
        print(f"DOCUMENT ID: {metadata.get('document_id')}")
        print(f"\nCHUNK TEXT:\n{document}")

    print(f"\n{'=' * 70}")
    print("TOTAL CHUNKS:", len(results["ids"]))


if __name__ == "__main__":
    inspect_chunks()
