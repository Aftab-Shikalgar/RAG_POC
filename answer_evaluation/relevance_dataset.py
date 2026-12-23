
#=====================================================================================
# IMPORTANT : In this answer evaluation process we are going to performce 2 parts
                # 1 - answer relevance evaluation
                # 2 - answer correctness evaluation

# So for answer relevance, we just need questions from this dataset, on that we will generate answers and ask gemini if the answers
# are relevant to the verfied answers we got through out answer generation and verfication pipeline(for same questions below) 

# For asnwer correctness we will be needing reference_answers

#=====================================================================================



relevance_dataset = [
    {
        "question": "What is machine learning?",
        "reference_answer": (
            "Machine learning models learn patterns from data."
        )
    },
    {
        "question": "What is deep learning?",
        "reference_answer": (
            "Deep learning uses neural networks with multiple layers."
        )
    },
    {
        "question": "How does a RAG system work?",
        "reference_answer": (
            "A RAG system retrieves relevant documents before "
            "generating an answer. It can evaluate whether the "
            "retrieved evidence is sufficient and expand retrieval "
            "or stop if the evidence is insufficient."
        )
    },
    {
        "question": "What does a vector database store?",
        "reference_answer": (
            "A vector database stores document embeddings and can "
            "also store document text, unique IDs, and metadata. "
            "It supports efficient similarity-based retrieval."
        )
    },
    {
        "question": "How are embeddings generated in a RAG system?",
        "reference_answer": (
            "Source documents are split into smaller text chunks. "
            "An embedding model such as Sentence Transformers "
            "converts each chunk into a numerical vector. The same "
            "model converts the user's question into a vector for "
            "comparison with document vectors."
        )
    },
    {
        "question": "How does semantic similarity search work?",
        "reference_answer": (
            "Semantic similarity search compares the embedding "
            "of a user query with document embeddings to identify "
            "potentially relevant passages. ChromaDB retrieves "
            "nearest candidates using vector distance. Similarity "
            "indicates semantic closeness, not evidence sufficiency."
        )
    },
    {
        "question": "Why is Cross-Encoder reranking used?",
        "reference_answer": (
            "A Cross-Encoder evaluates each query-document pair "
            "together and produces a relevance score. Candidates "
            "are sorted by this score so higher-scoring documents "
            "appear first. Reranking improves candidate ordering "
            "but does not guarantee sufficient evidence."
        )
    },
    {
        "question": "How does a RAG system determine whether retrieved evidence is sufficient?",
        "reference_answer": (
            "An LLM can evaluate whether the retrieved and reranked "
            "passages contain enough information to answer the "
            "question. It returns a sufficiency decision and reason. "
            "If evidence is insufficient, the application can expand "
            "retrieval or stop without generating an unsupported answer."
        )
    }
]