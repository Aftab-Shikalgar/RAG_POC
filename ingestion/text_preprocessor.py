import re

def preprocess_text(text: str) -> str:
    """
    Clean extracted document text while preserving
    meaningful paragraph boundaries and content.
    """

    # Normalize Windows and old Mac line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Normalize non-breaking spaces
    text = text.replace("\u00a0", " ")

    # Replace multiple spaces and tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # If there are 3 or more \n, make it just 2 \n. It will deal with the cases where there is big line spacing between parapraphs 
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    return text


if __name__ == "__main__":

    sample = """
        Machine   Learning


        is a subset of AI.

        
        
        

        Deep Learning uses neural networks.
    """

    cleaned_text = preprocess_text(sample)

    print("Original Text:")
    print(sample)

    print("\nCleaned Text:")
    print(cleaned_text)