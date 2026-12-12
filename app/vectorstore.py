"""
vectorstore.py
Local persistent Chroma vector store, plus a lightweight keyword score
so we can do hybrid (semantic + keyword) retrieval without extra infra.
"""
import os
import re
from collections import Counter

import chromadb
from chromadb.config import Settings

from . import llm

PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma")


class VectorStore:
    def __init__(self, persist_dir: str = PERSIST_DIR):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection("documents")

    def add_chunks(self, chunks: list):
        if not chunks:
            return
        ids = [f"{c.doc_name}::{c.chunk_id}" for c in chunks]
        texts = [c.text for c in chunks]
        embeddings = llm.embed_batch(texts)
        metadatas = [
            {"doc_name": c.doc_name, "page": c.page, "chunk_id": c.chunk_id}
            for c in chunks
        ]
        self.collection.upsert(
            ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas
        )

    def list_documents(self) -> list:
        data = self.collection.get()
        return sorted({m["doc_name"] for m in data["metadatas"]}) if data["metadatas"] else []

    def delete_document(self, doc_name: str):
        self.collection.delete(where={"doc_name": doc_name})

    def _keyword_score(self, query: str, text: str) -> float:
        q_terms = Counter(re.findall(r"\w+", query.lower()))
        t_terms = Counter(re.findall(r"\w+", text.lower()))
        if not q_terms:
            return 0.0
        overlap = sum(min(q_terms[w], t_terms[w]) for w in q_terms)
        return overlap / max(sum(q_terms.values()), 1)

    def search(self, query: str, top_k: int = 5, doc_filter: list = None) -> list:
        """Hybrid search: semantic similarity (Chroma) blended with a
        keyword overlap score, then simple rerank by combined score."""
        where = {"doc_name": {"$in": doc_filter}} if doc_filter else None
        query_embedding = llm.embed_text(query)

        n_candidates = min(max(top_k * 4, 10), 40)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_candidates,
            where=where,
        )

        if not results["documents"] or not results["documents"][0]:
            return []

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        scored = []
        for doc, meta, dist in zip(docs, metas, distances):
            semantic_score = 1 - dist  # cosine distance -> similarity
            keyword_score = self._keyword_score(query, doc)
            combined = 0.75 * semantic_score + 0.25 * keyword_score
            scored.append(
                {
                    "text": doc,
                    "doc_name": meta["doc_name"],
                    "page": meta["page"],
                    "score": combined,
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]
