
from pathlib import Path

from ingestion.vector_store import ingest_and_store
from semantic_search import run_rag_pipeline


def ingest_document():

    file_path = input("\nEnter document path: ").strip().strip('"')

    if not file_path:
        print("File path cannot be empty.")
        return

    path = Path(file_path)

    if not path.exists():
        print("File does not exist. Please check the path.")
        return

    if not path.is_file():
        print("The provided path is not a file.")
        return

    if path.suffix.lower() not in (".pdf", ".txt"):
        print("Unsupported file format. Only PDF and TXT are supported.")
        return

    try:
        print("\nStarting document ingestion...")
        ingest_and_store(str(path))

    except Exception as e:
        print(f"\nDocument ingestion failed: {e}")


def ask_question():

    query = input("\nEnter your question: ").strip()

    if not query:
        print("Question cannot be empty.")
        return

    try:
        print("\nProcessing your question...")
        result = run_rag_pipeline(query)

        # The existing pipeline prints its answer and verification details.
        # Its return value is retained for future UI integration.

        if result is None:
            print("\nThe pipeline did not return a result.")

    except Exception as e:
        print(f"\nQuestion processing failed: {e}")


def main():

    while True:

        print("\n========== RAG APPLICATION ==========")
        print("1. Ingest Document")
        print("2. Ask a Question")
        print("3. Exit")

        choice = input("\nEnter your choice (1-3): ").strip()

        if choice == "1":
            ingest_document()

        elif choice == "2":
            ask_question()

        elif choice == "3":
            print("\nExiting RAG application.")
            break

        else:
            print("\nInvalid choice. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
