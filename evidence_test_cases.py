test_cases = [

    # =========================================================
    # CATEGORY A: CLEARLY SUFFICIENT EVIDENCE (5 TESTS)
    # =========================================================

    {
        "id": 1,
        "category": "sufficient",
        "question": "Which vector database does this application use?",
        "passages": [
            "This application uses ChromaDB as its vector database. "
            "It stores document embeddings, text, unique IDs, and "
            "metadata in a persistent collection."
        ],
        "expected": True,
        "explanation": "The passage explicitly identifies ChromaDB."
    },

    {
        "id": 2,
        "category": "sufficient",
        "question": "How are document embeddings generated?",
        "passages": [
            "Source documents are split into smaller text chunks. "
            "Sentence Transformers converts each chunk into a numerical "
            "vector representing its semantic information."
        ],
        "expected": True,
        "explanation": "The passage directly explains embedding generation."
    },

    {
        "id": 3,
        "category": "sufficient",
        "question": "How does semantic similarity search work?",
        "passages": [
            "Semantic search compares the embedding of a user query "
            "with document embeddings to identify potentially relevant "
            "passages. ChromaDB retrieves nearby candidates using "
            "vector distance."
        ],
        "expected": True,
        "explanation": "The passage explains the essential search process."
    },

    {
        "id": 4,
        "category": "sufficient",
        "question": "How does Cross-Encoder reranking work?",
        "passages": [
            "A Cross-Encoder evaluates each query-document pair together "
            "and produces a relevance score. Candidates are sorted by "
            "score so that higher-scoring candidates appear first."
        ],
        "expected": True,
        "explanation": "The passage explains scoring and ranking."
    },

    {
        "id": 5,
        "category": "sufficient",
        "question": "What happens when the evidence evaluator finds "
                   "insufficient evidence?",
        "passages": [
            "If the retrieved passages are insufficient, a RAG system "
            "can expand retrieval to obtain additional candidates. "
            "If the evidence remains insufficient, it should stop "
            "safely rather than generate an unsupported answer."
        ],
        "expected": True,
        "explanation": "The passage explains both recovery and safe stopping."
    },


    # =========================================================
    # CATEGORY B: CLEARLY INSUFFICIENT EVIDENCE (5 TESTS)
    # =========================================================

    {
        "id": 6,
        "category": "insufficient",
        "question": "Which vector database does this application use?",
        "passages": [
            "Vector databases store embeddings for similarity search."
        ],
        "expected": False,
        "explanation": "The passage does not identify the database."
    },

    {
        "id": 7,
        "category": "insufficient",
        "question": "How are document embeddings generated?",
        "passages": [
            "ChromaDB stores embeddings, document text, unique IDs, "
            "and metadata in a persistent collection."
        ],
        "expected": False,
        "explanation": "Storage is described, but embedding generation is not."
    },

    {
        "id": 8,
        "category": "insufficient",
        "question": "How does Cross-Encoder reranking work?",
        "passages": [
            "Sentence Transformers converts text chunks into numerical "
            "vectors representing semantic information."
        ],
        "expected": False,
        "explanation": "The passage discusses embeddings, not reranking."
    },

    {
        "id": 9,
        "category": "insufficient",
        "question": "What should the application do if evidence remains "
                   "insufficient after expanded retrieval?",
        "passages": [
            "ChromaDB retrieves candidate documents using vector distance. "
            "A Cross-Encoder scores query-document pairs."
        ],
        "expected": False,
        "explanation": "The passages do not establish the safe-stopping behavior."
    },

    {
        "id": 10,
        "category": "insufficient",
        "question": "What is the similarity threshold configured in "
                   "this application?",
        "passages": [
            "Similarity thresholds can be used to filter retrieved "
            "documents. Higher similarity generally indicates greater "
            "semantic closeness."
        ],
        "expected": False,
        "explanation": "The passages do not specify the configured value."
    },


    # =========================================================
    # CATEGORY C: PARTIALLY SUFFICIENT EVIDENCE (5 TESTS)
    # =========================================================

    {
        "id": 11,
        "category": "partial",
        "question": "Explain embedding generation and vector database "
                   "storage.",
        "passages": [
            "Sentence Transformers converts text chunks into numerical "
            "vectors representing semantic information."
        ],
        "expected": False,
        "explanation": "Embedding generation is covered, but storage is not."
    },

    {
        "id": 12,
        "category": "partial",
        "question": "Explain semantic retrieval, Cross-Encoder reranking, "
                   "and evidence sufficiency evaluation.",
        "passages": [
            "Semantic search compares query embeddings with document "
            "embeddings to retrieve relevant candidates.",
            "A Cross-Encoder scores query-document pairs and sorts "
            "candidates by relevance."
        ],
        "expected": False,
        "explanation": "Evidence sufficiency evaluation is not explained."
    },

    {
        "id": 13,
        "category": "partial",
        "question": "Explain how a RAG system generates embeddings, "
                   "stores documents, and reranks retrieved candidates.",
        "passages": [
            "Sentence Transformers converts text chunks into numerical "
            "vectors.",
            "ChromaDB stores document text, embeddings, IDs, and metadata."
        ],
        "expected": False,
        "explanation": "The passages omit Cross-Encoder reranking."
    },

    {
        "id": 14,
        "category": "partial",
        "question": "Explain how evidence sufficiency is evaluated and "
                   "how unsupported answers are prevented.",
        "passages": [
            "An LLM can judge whether retrieved passages contain enough "
            "information to answer a question."
        ],
        "expected": False,
        "explanation": "Evaluation is described, but the safe-stopping "
                      "behavior is not established."
    },

    {
        "id": 15,
        "category": "partial",
        "question": "Explain embedding generation, semantic retrieval, "
                   "and evidence sufficiency evaluation.",
        "passages": [
            "Sentence Transformers converts text chunks into vectors.",
            "Semantic search compares query and document embeddings "
            "to retrieve potentially relevant passages."
        ],
        "expected": False,
        "explanation": "The evidence evaluator's role is missing."
    },


    # =========================================================
    # CATEGORY D: TRICKY EVIDENCE (5 TESTS)
    # =========================================================

    {
        "id": 16,
        "category": "tricky",
        "question": "Which vector database does this application use?",
        "passages": [
            "ChromaDB is one popular vector database.",
            "FAISS is another library used for vector similarity search."
        ],
        "expected": False,
        "explanation": "The passages list alternatives but do not identify "
                      "which one this application uses."
    },

    {
        "id": 17,
        "category": "tricky",
        "question": "What is the similarity threshold configured in "
                   "this application?",
        "passages": [
            "The application currently uses a similarity threshold "
            "of 0.2.",
            "An experimental keyword-versus-semantic search section "
            "uses a temporary threshold of 0.4."
        ],
        "expected": True,
        "explanation": "The main configured threshold is identified as 0.2; "
                      "the second value is explicitly experimental."
    },

    {
        "id": 18,
        "category": "tricky",
        "question": "Does a high similarity score guarantee that a passage "
                   "contains sufficient evidence to answer the question?",
        "passages": [
            "Similarity scores indicate semantic closeness, not whether "
            "a passage contains sufficient evidence to answer a question."
        ],
        "expected": True,
        "explanation": "The passage directly answers the question."
    },

    {
        "id": 19,
        "category": "tricky",
        "question": "How does Cross-Encoder reranking work?",
        "passages": [
            "A Cross-Encoder evaluates query-document pairs and produces "
            "relevance scores.",
            "A Cross-Encoder does not evaluate query-document pairs "
            "or produce relevance scores."
        ],
        "expected": False,
        "explanation": "The evidence directly contradicts itself."
    },

    {
        "id": 20,
        "category": "tricky",
        "question": "Which embedding model does this application use?",
        "passages": [
            "Sentence Transformers provides models for generating "
            "text embeddings.",
            "The application uses ChromaDB to store vectors and metadata."
        ],
        "expected": False,
        "explanation": "Neither passage identifies the specific embedding "
                      "model used by the application."
    }

]


print("Total test cases:", len(test_cases))

for category in ["sufficient", "insufficient", "partial", "tricky"]:
    count = sum(
        1 for test in test_cases
        if test["category"] == category
    )
    print(f"{category}: {count}")