
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk

nltk.download("stopwords")

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


# Why class and not a function
# If we use one function, we would rebuild the BM25 index every time we execute a search.

class SparseRetriever:

    def __init__(self, collection):

        # Existing ChromaDB collection
        self.collection = collection

        # Original chunk records
        self.documents: List[Dict[str, Any]] = []

        # Tokenized version of original chunks
        self.tokenized_corpus: List[List[str]] = []

        # BM25 index
        self.bm25: Optional[BM25Okapi] = None

    def load_documents(self, where=None):

        # Prepare ChromaDB retrieval arguments
        get_args = {
            "include": ["documents", "metadatas"]
        }

        # Apply metadata filter if provided
        if where is not None:
            get_args["where"] = where

        results = self.collection.get(**get_args)

        self.documents = []

        for chunk_id, text, metadata in zip(
            results["ids"],
            results["documents"],
            results["metadatas"]
        ):

            if text is None or not text.strip():
                continue

            self.documents.append({
                "id": chunk_id,
                "document": text,
                "metadata": metadata or {}
            })

        return self.documents

    @staticmethod
    def tokenize(text: str) -> List[str]:

        tokens = re.findall(r"\b\w+\b", text.lower())

        tokens = [
            STEMMER.stem(token)
            for token in tokens
            if token not in STOP_WORDS
        ]

        return tokens

    def build_index(self, where=None):

        # Load original documents
        self.load_documents(where=where)   # this where is specifically for evaluation, as we need to fetch 1 particular doc at that time

        # Tokenize documents
        self.tokenized_corpus = []
        valid_documents = []

        for document in self.documents:

            tokens = self.tokenize(document["document"])

            # Skip documents that produce no tokens
            if not tokens:
                continue

            self.tokenized_corpus.append(tokens)
            valid_documents.append(document)

        # Keep original documents aligned with tokenized corpus
        self.documents = valid_documents

        if not self.tokenized_corpus:
            self.bm25 = None
            raise ValueError("No valid documents available for BM25 indexing.")

        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print("BM25 index successfully built!")
        print("Total indexed documents:", len(self.tokenized_corpus))

        return self.bm25

    
    def search(self, query: str, top_k: int = 5):

        if top_k <= 0:
            return []

        # Validate query
        if not query or not query.strip():
            return []

        if self.bm25 is None:
            raise RuntimeError("BM25 index is not built. Call build_index() first.")

        # Tokenize query
        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        # Calculate BM25 scores for all documents
        scores = self.bm25.get_scores(query_tokens)

        # Identify documents containing at least one query term
        query_terms = set(query_tokens)

        candidates = []

        for idx, (document, tokens, score) in enumerate(
            zip(self.documents, self.tokenized_corpus, scores)
        ):

            if query_terms.isdisjoint(tokens):
                continue

            candidates.append((idx, float(score)))

        # Sort by BM25 score (highest first)
        candidates.sort(key=lambda item: item[1], reverse=True)

        # Return top-k original documents with their scores
        results = []

        for idx, score in candidates[:top_k]:

            results.append({
                **self.documents[idx],   # dict unpack **
                "bm25_score": score
            })

        return results

