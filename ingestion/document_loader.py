import pymupdf                           # Opens PDF files and extracts text.
from pathlib import Path              # to handle file peths across OS
from typing import List, Dict, Any   

def load_document(file_path: str) -> List[Dict[str, Any]]:
    """
    Load a PDF or TXT document and return extracted text
    along with source metadata.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    file_extension = path.suffix.lower()

    supported_extensions = {".pdf", ".txt"}        # For now I am expecting only PDF and Text file as an input

    if file_extension not in supported_extensions:
        raise ValueError(
            f"Unsupported file type: {file_extension}. "
            "Supported formats are PDF and TXT."
        )

    if file_extension == ".pdf":
        documents = []

        try:
            with pymupdf.open(path) as pdf:

                if pdf.is_encrypted:
                    raise ValueError(
                        f"Password-protected PDF is not supported: {path.name}"
                    )

                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text("text").strip()

                    if not text:
                        continue  # OCR is not supported in this version

                    documents.append({
                        "text": text,
                        "metadata": {
                            "source": path.name,
                            "file_type": "pdf",
                            "page": page_number
                        }
                    })

            return documents

        except pymupdf.FileDataError as error:
            raise ValueError(
                f"Unable to open PDF. The file may be corrupted: {path.name}"
            ) from error
    
    elif file_extension == ".txt":
        try:
            text = path.read_text(encoding="utf-8").strip()

        except UnicodeDecodeError as error:
            raise ValueError(
                f"Unable to decode TXT file using UTF-8: {path.name}"
            ) from error

        if not text:
            return []

        return [{
            "text": text,
            "metadata": {
                "source": path.name,
                "file_type": "txt"
            }
        }]


if __name__ == "__main__":

    # result = load_document("C:/Users/aftab/downloads/referednce format.pdf")
    result = load_document("D:/LLM-ChromaDB-RAG-LangChain/Plan/00_Plan.txt")

    for document in result:
        print("Metadata:", document["metadata"])
        print("Text:", document["text"][:100])
        print("-" * 50)