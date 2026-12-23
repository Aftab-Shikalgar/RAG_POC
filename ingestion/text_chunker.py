
from sentence_transformers import SentenceTransformer
from typing import List
import re


# ==================================================
# 1. MODEL AND CONFIGURATION
# ==================================================

model = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = model.tokenizer

# Require a fast tokenizer for direct backend operations.
if not tokenizer.is_fast:
    raise RuntimeError("A fast tokenizer is required.")

backend_tokenizer = tokenizer.backend_tokenizer

# CRITICAL: Disable truncation for long-document token counting.
backend_tokenizer.no_truncation()

CHUNK_SIZE = 220
CHUNK_OVERLAP = 40

MAX_SEQUENCE_LENGTH = model.max_seq_length

SPECIAL_TOKEN_COUNT = tokenizer.num_special_tokens_to_add(
    pair=False
)

MAX_CONTENT_TOKENS = min(
    CHUNK_SIZE,
    MAX_SEQUENCE_LENGTH - SPECIAL_TOKEN_COUNT
)


# ==================================================
# 2. TOKEN COUNTING
# ==================================================


def get_token_ids(text: str) -> List[int]:
    """Return all content token IDs without truncation."""

    if not text:
        return []

    # model.encode() may reconfigure the shared tokenizer.
    # Disable truncation immediately before every direct encoding.
    backend_tokenizer.no_truncation()

    encoding = backend_tokenizer.encode(
        text,
        add_special_tokens=False
    )

    return encoding.ids



def count_tokens(text: str) -> int:
    """Count content tokens without special tokens."""

    return len(get_token_ids(text))


def count_model_tokens(text: str) -> int:
    """Count content tokens plus model special tokens."""

    return count_tokens(text) + SPECIAL_TOKEN_COUNT


# ==================================================
# 3. SENTENCE SPLITTING
# ==================================================

def split_into_sentences(text: str) -> List[str]:
    """
    Split text at basic sentence-ending punctuation.

    This is a practical heuristic. Abbreviations and
    decimal numbers may need a more advanced splitter.
    """

    if not text or not text.strip():
        return []

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ==================================================
# 4. TOKEN-BASED FALLBACK
# ==================================================

def split_by_tokens(text: str) -> List[str]:
    """
    Split an exceptionally long sentence into pieces
    that fit within MAX_CONTENT_TOKENS.

    Used only when an individual sentence is oversized.
    """

    if not text or not text.strip():
        return []

    token_ids = get_token_ids(text)

    chunks = []
    start = 0

    while start < len(token_ids):

        end = min(
            start + MAX_CONTENT_TOKENS,
            len(token_ids)
        )

        chunk_text = ""

        # Decode and verify the actual resulting token count.
        while end > start:

            current_ids = token_ids[start:end]

            chunk_text = tokenizer.decode(
                current_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )

            if count_tokens(chunk_text) <= MAX_CONTENT_TOKENS:
                break

            end -= 1

        if end <= start:
            raise ValueError(
                "Unable to create a valid token-sized chunk."
            )

        chunks.append(chunk_text)

        start = end

    return chunks


# ==================================================
# 5. PREPARE SENTENCE UNITS
# ==================================================

def prepare_sentence_units(text: str) -> List[str]:
    """
    Keep complete sentences intact whenever possible.

    Split only sentences that exceed the content-token limit.
    """

    sentences = split_into_sentences(text)

    sentence_units = []

    for sentence in sentences:

        if count_tokens(sentence) <= MAX_CONTENT_TOKENS:

            sentence_units.append(sentence)

        else:

            sentence_units.extend(
                split_by_tokens(sentence)
            )

    return sentence_units


# ==================================================
# 6. SELECT OVERLAP
# ==================================================

def select_overlap(
    previous_units: List[str],
    next_unit: str
) -> List[str]:
    """
    Select complete previous units for the next chunk.

    The overlap:
    - Targets 40 tokens.
    - Never exceeds 40 tokens.
    - Must leave room for the next new unit.
    """

    selected_units = []

    # Select the largest suffix that fits the overlap target.

    for unit in reversed(previous_units):

        candidate = [unit] + selected_units

        candidate_text = " ".join(candidate)

        if count_tokens(candidate_text) <= CHUNK_OVERLAP:

            selected_units = candidate

        else:

            break

    # Ensure the overlap plus the next new unit fits.

    while selected_units:

        candidate_units = selected_units + [next_unit]

        candidate_text = " ".join(candidate_units)

        if count_tokens(candidate_text) <= MAX_CONTENT_TOKENS:
            break

        selected_units.pop(0)

    return selected_units


# ==================================================
# 7. SENTENCE-AWARE SLIDING-WINDOW CHUNKING
# ==================================================

def build_sentence_chunks(text: str) -> List[str]:

    if not text or not text.strip():
        return []

    sentence_units = prepare_sentence_units(text)

    if not sentence_units:
        return []

    chunks = []

    # Points to the next unit not yet consumed.
    position = 0

    # Contains only new units from the previous chunk.
    previous_new_units = []

    while position < len(sentence_units):

        # ------------------------------------------
        # Step 1: Select overlap before new content
        # ------------------------------------------

        overlap_units = []

        if previous_new_units:

            overlap_units = select_overlap(
                previous_new_units,
                sentence_units[position]
            )

        current_units = overlap_units.copy()

        # ------------------------------------------
        # Step 2: Add new content
        # ------------------------------------------

        new_units = []

        while position < len(sentence_units):

            next_unit = sentence_units[position]

            candidate_units = current_units + [next_unit]

            candidate_text = " ".join(candidate_units)

            if count_tokens(candidate_text) <= MAX_CONTENT_TOKENS:

                current_units.append(next_unit)
                new_units.append(next_unit)

                position += 1

            else:

                # Do not discard already-consumed content.
                break

        # ------------------------------------------
        # Step 3: Guarantee forward progress
        # ------------------------------------------

        if not new_units:

            raise ValueError(
                "Chunking could not consume new content."
            )

        # ------------------------------------------
        # Step 4: Create chunk
        # ------------------------------------------

        chunk_text = " ".join(current_units).strip()

        content_tokens = count_tokens(chunk_text)

        if content_tokens > MAX_CONTENT_TOKENS:

            raise ValueError(
                f"Chunk exceeds content limit: "
                f"{content_tokens} tokens."
            )

        chunks.append(chunk_text)

        # Only newly consumed units are eligible for
        # the next chunk's overlap.

        previous_new_units = new_units.copy()

    return chunks


# ==================================================
# 8. FINAL MODEL VALIDATION
# ==================================================

def validate_chunks(chunks: List[str]) -> bool:

    for index, chunk in enumerate(chunks):

        content_tokens = count_tokens(chunk)

        model_tokens = count_model_tokens(chunk)

        if content_tokens > MAX_CONTENT_TOKENS:

            raise ValueError(
                f"Chunk {index + 1} exceeds content limit. "
                f"Content tokens: {content_tokens}"
            )

        if model_tokens > MAX_SEQUENCE_LENGTH:

            raise ValueError(
                f"Chunk {index + 1} exceeds model sequence limit. "
                f"Model tokens: {model_tokens}, "
                f"Maximum: {MAX_SEQUENCE_LENGTH}"
            )

    return True


# ==================================================
# 9. COMPLETE CHUNKING PIPELINE
# ==================================================

def chunk_document(text: str) -> List[str]:

    chunks = build_sentence_chunks(text)

    validate_chunks(chunks)

    return chunks


# ==================================================
# 10. OVERLAP MEASUREMENT
# ==================================================

def calculate_overlap(
    previous_chunk: str,
    current_chunk: str
) -> int:
    """Calculate the longest matching token suffix/prefix."""

    previous_tokens = get_token_ids(previous_chunk)
    current_tokens = get_token_ids(current_chunk)

    maximum = min(
        len(previous_tokens),
        len(current_tokens)
    )

    for size in range(maximum, 0, -1):

        if previous_tokens[-size:] == current_tokens[:size]:
            return size

    return 0


def remove_sentence_overlap(
    previous_chunk: str,
    current_chunk: str
) -> List[str]:
    """Remove duplicated complete sentences from a chunk."""

    previous_sentences = split_into_sentences(previous_chunk)
    current_sentences = split_into_sentences(current_chunk)

    maximum = min(
        len(previous_sentences),
        len(current_sentences)
    )

    for size in range(maximum, 0, -1):

        if previous_sentences[-size:] == current_sentences[:size]:
            return current_sentences[size:]

    return current_sentences


# ==================================================
# 11. TESTING
# ==================================================

if __name__ == "__main__":

    # ==============================================
    # TEST 1: NORMAL DOCUMENT
    # ==============================================

    print("\n========== TEST 1: NORMAL DOCUMENT ==========")

    sample_text = """
    Machine learning models learn patterns from data.
    These models use algorithms to identify relationships.

    Deep learning uses multiple layers of neural networks.
    These layers learn complex representations.

    Natural language processing helps computers understand text.
    """

    normal_chunks = chunk_document(sample_text)

    for index, chunk in enumerate(normal_chunks, start=1):

        print(f"\nChunk {index}")
        print("Content tokens:", count_tokens(chunk))
        print("Model tokens:", count_model_tokens(chunk))
        print("Text:", chunk)

    assert len(normal_chunks) >= 1
    assert validate_chunks(normal_chunks)

    print("Test 1 passed!")


    # ==============================================
    # TEST 2: LARGE DOCUMENT
    # ==============================================

    print("\n========== TEST 2: LARGE DOCUMENT ==========")

    large_text = (
        "Machine learning models learn patterns from data. "
        "These models use algorithms to identify relationships. "
        "Deep learning uses neural networks with multiple layers. "
    ) * 50

    large_chunks = chunk_document(large_text)

    for index, chunk in enumerate(large_chunks, start=1):

        print(
            f"Chunk {index}: "
            f"{count_tokens(chunk)} content tokens, "
            f"{count_model_tokens(chunk)} model tokens"
        )

    assert len(large_chunks) > 1
    assert validate_chunks(large_chunks)

    print("Original content tokens:", count_tokens(large_text))
    print("Total chunks:", len(large_chunks))
    print("Test 2 passed!")


    # ==============================================
    # TEST 3: EMBEDDING GENERATION
    # ==============================================

    print("\n========== TEST 3: EMBEDDING GENERATION ==========")

    embeddings = model.encode(
        large_chunks,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    print("Number of chunks:", len(large_chunks))
    print("Number of embeddings:", len(embeddings))
    print("Embedding shape:", embeddings.shape)

    assert embeddings.shape[0] == len(large_chunks)
    assert embeddings.shape[1] == model.get_embedding_dimension()

    print("Test 3 passed!")


    # ==============================================
    # TEST 4: TEXT PRESERVATION
    # ==============================================

    print("\n========== TEST 4: TEXT PRESERVATION ==========")

    original_sentences = [
        f"Document section {i} explains a unique concept "
        f"about machine learning and information retrieval."
        for i in range(1, 151)
    ]

    original_text = " ".join(original_sentences)

    preservation_chunks = chunk_document(original_text)

    reconstructed_sentences = []

    for index, chunk in enumerate(preservation_chunks):

        if index == 0:
            reconstructed_sentences.extend(
                split_into_sentences(chunk)
            )
        else:
            reconstructed_sentences.extend(
                remove_sentence_overlap(
                    preservation_chunks[index - 1],
                    chunk
                )
            )

    print("Original sentences:", len(original_sentences))
    print("Reconstructed sentences:", len(reconstructed_sentences))

    assert reconstructed_sentences == original_sentences, (
        "Text preservation failed: content was lost, "
        "reordered, or modified."
    )

    print("Test 4 passed!")


    # ==============================================
    # TEST 5: OVERLAP VALIDATION
    # ==============================================

    print("\n========== TEST 5: OVERLAP VALIDATION ==========")

    overlap_test_text = " ".join(
        f"Document section number {i} discusses a unique topic "
        f"about machine learning and information retrieval."
        for i in range(1, 101)
    )

    overlap_chunks = chunk_document(overlap_test_text)

    overlap_results = []

    for index in range(len(overlap_chunks) - 1):

        overlap_count = calculate_overlap(
            overlap_chunks[index],
            overlap_chunks[index + 1]
        )

        overlap_results.append(overlap_count)

        print(
            f"Chunk {index + 1} -> Chunk {index + 2}: "
            f"{overlap_count} overlapping tokens"
        )

    if overlap_results:

        print(
            "Average overlap:",
            round(sum(overlap_results) / len(overlap_results), 2)
        )

        print("Minimum overlap:", min(overlap_results))
        print("Maximum overlap:", max(overlap_results))

    print("Configured overlap target:", CHUNK_OVERLAP)
    print("Test 5 completed!")


    # ==============================================
    # TEST 6: EXCEPTIONALLY LONG SENTENCE
    # ==============================================

    print("\n========== TEST 6: LONG SENTENCE FALLBACK ==========")

    # One long sentence: no sentence-ending punctuation
    # until the very end.

    long_sentence = (
        "This is an exceptionally long sentence containing "
        "many repeated words and phrases to test the token "
        "based fallback mechanism "
    ) * 250 + "."

    original_long_token_count = count_tokens(long_sentence)

    print("Original content tokens:", original_long_token_count)

    assert original_long_token_count > 1000, (
        "Long input appears to be truncated. "
        f"Only {original_long_token_count} tokens were counted."
    )
    
    long_chunks = chunk_document(long_sentence)

    print("Generated chunks:", len(long_chunks))

    for index, chunk in enumerate(long_chunks, start=1):

        print(
            f"Chunk {index}: "
            f"{count_tokens(chunk)} content tokens, "
            f"{count_model_tokens(chunk)} model tokens"
        )

    assert len(long_chunks) > 1
    assert validate_chunks(long_chunks)

    assert all(
        count_tokens(chunk) <= MAX_CONTENT_TOKENS
        for chunk in long_chunks
    )

    print("Test 6 passed!")


    # ==============================================
    # TEST 7: EMPTY INPUT
    # ==============================================

    print("\n========== TEST 7: EMPTY INPUT ==========")

    assert chunk_document("") == []
    assert chunk_document("   \n  ") == []

    print("Empty input handled correctly.")
    print("Test 7 passed!")


    # ==============================================
    # FINAL RESULT
    # ==============================================

    print("\n========== ALL 7 TESTS COMPLETED ==========")
