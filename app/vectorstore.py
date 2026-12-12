"""Chroma storage with hybrid search: 75% vector similarity, 25% BM25 keyword score."""

import re
from collections.abc import Callable
from pathlib import Path

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Plus

from . import llm
from .ingestion import Chunk

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma"
VECTOR_WEIGHT = 0.75
KEYWORD_WEIGHT = 0.25

# Words so common that matching them says nothing about a clause.
STOPWORDS = set(
    "a an and any are as at be by can do does for from have how i if in is it long many may me "
    "much must my of on or our shall that the their this to was we what when where which who "
    "will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case words without stopwords or a plural s, so "invoice" matches "Invoices"."""
    words = re.findall(r"\w+", text.lower())
    return [
        word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
        for word in words
        if word not in STOPWORDS
    ]


def keyword_scores(query: str, texts: list[str]) -> list[float]:
    """BM25 scores scaled so that the best match is 1. All are 0 if no query word appears."""
    words = set(tokenize(query))
    if not words:
        return [0.0] * len(texts)
    documents = [tokenize(text) for text in texts]
    raw = BM25Plus([document or [""] for document in documents]).get_scores(list(words))
    # BM25Plus gives every document a small base score, so drop those that share no word.
    scores = [
        float(score) if words & set(document) else 0.0
        for score, document in zip(raw, documents, strict=True)
    ]
    best = max(scores)
    return [score / best if best > 0 else 0.0 for score in scores]


class VectorStore:
    def __init__(
        self,
        path: str | Path = DATA_DIR,
        embed_documents: Callable[[list[str]], list[list[float]]] = llm.embed_documents,
        embed_query: Callable[[str], list[float]] = llm.embed_query,
    ):
        client = chromadb.PersistentClient(str(path), Settings(anonymized_telemetry=False))
        # Chroma measures squared L2 distance unless told otherwise. The blend needs cosine.
        self.collection = client.get_or_create_collection(
            "clauses", configuration={"hnsw": {"space": "cosine"}}
        )
        self._embed_documents = embed_documents
        self._embed_query = embed_query

    def add_document(self, chunks: list[Chunk]) -> None:
        """Index one document, replacing any earlier version with the same name."""
        vectors = self._embed_documents([chunk.text for chunk in chunks])
        self.delete_document(chunks[0].doc_name)
        self.collection.add(
            ids=[f"{chunk.doc_name}::{chunk.chunk_id}" for chunk in chunks],
            embeddings=vectors,
            documents=[chunk.text for chunk in chunks],
            metadatas=[{"doc_name": chunk.doc_name, "page": chunk.page} for chunk in chunks],
        )

    def list_documents(self) -> list[str]:
        return sorted({meta["doc_name"] for meta in self.collection.get()["metadatas"]})

    def delete_document(self, doc_name: str) -> None:
        self.collection.delete(where={"doc_name": doc_name})

    def search(self, query: str, top_k: int = 5, doc_names: list[str] | None = None) -> list[dict]:
        where = {"doc_name": {"$in": doc_names}} if doc_names else None
        stored = self.collection.get(where=where)
        if not stored["ids"]:
            return []

        # Every clause gets both scores, so an exact keyword match is never missed
        # because its vector ranked low. Fine for the thousands of clauses one person uploads.
        found = self.collection.query(
            query_embeddings=[self._embed_query(query)],
            n_results=len(stored["ids"]),
            where=where,
            include=["distances"],
        )
        similarity = {
            id_: 1 - distance
            for id_, distance in zip(found["ids"][0], found["distances"][0], strict=True)
        }
        keywords = keyword_scores(query, stored["documents"])

        results = [
            {
                "text": text,
                "doc_name": meta["doc_name"],
                "page": meta["page"],
                "score": VECTOR_WEIGHT * similarity.get(id_, 0.0) + KEYWORD_WEIGHT * keyword,
            }
            for id_, text, meta, keyword in zip(
                stored["ids"], stored["documents"], stored["metadatas"], keywords, strict=True
            )
        ]
        return sorted(results, key=lambda result: result["score"], reverse=True)[:top_k]
