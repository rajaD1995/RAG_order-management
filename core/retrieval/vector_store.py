"""
Thin wrapper around ChromaDB for the vector half of hybrid search.
Designed so swapping to Qdrant/Pinecone later only requires a new class
implementing the same `upsert` / `query` / `delete` interface.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE — what's a "vector database"?
# ============================================================================
# A normal database (like a SQL table) finds rows by EXACT match on a
# column ("WHERE customer_name = 'Nextech'"). A vector database instead
# finds rows by SIMILARITY between number-vectors — "give me the 50
# chunks whose embedding vector is closest to this query's embedding
# vector." That "find nearest vectors" operation is called Approximate
# Nearest Neighbor (ANN) search, and ChromaDB does it for us under the
# hood using an algorithm called HNSW (mentioned in the project spec) —
# you don't need to implement that algorithm yourself, just call
# `collection.query(...)`.
#
# This class is a thin WRAPPER (a design pattern sometimes called an
# "adapter") around ChromaDB's actual API. Why bother wrapping it instead
# of calling ChromaDB directly everywhere in the codebase? So that if you
# later switch to Qdrant or Pinecone (mentioned as an upgrade path in the
# project spec), you only need to write ONE new class with the same
# method names (`upsert`, `query`, `delete`) — nothing else in the
# codebase has to change, because `hybrid_retriever.py` only ever talks to
# this wrapper's interface, never to ChromaDB directly.
#
# "metadata" here (customer_name, department, document_type, ...) is what
# lets the retriever do `where={"customer_name": "Nextech"}` — a normal
# exact-match filter applied BEFORE the similarity search runs, narrowing
# the search space. This is how the hybrid_retriever's `filters` parameter
# actually gets enforced.
# ============================================================================


from typing import Any, Dict, List, Optional

import chromadb

from models.data_models import Chunk
from utils.config_loader import get
from logger.log_manager import log_info


class ChromaVectorStore:
    def __init__(self, collection_name: Optional[str] = None):
        persist_dir = get("vector_db.persist_dir", "./data/chroma")
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection_name = collection_name or get("vector_db.collection_static", "om_static_docs")
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def upsert(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[self._chunk_metadata(c) for c in chunks],
        )
        log_info("vector_store_upsert", collection=self.collection_name, count=len(chunks))

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 50,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )
        hits = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        for i in range(len(ids)):
            hits.append(
                {
                    "chunk_id": ids[i],
                    "text": docs[i],
                    "metadata": metas[i],
                    "distance": dists[i],
                    "score": 1.0 - dists[i],  # cosine distance -> similarity
                }
            )
        return hits

    def delete(self, chunk_ids: List[str]) -> None:
        if chunk_ids:
            self.collection.delete(ids=chunk_ids)

    def delete_by_source(self, source_path: str) -> None:
        self.collection.delete(where={"source_path": source_path})

    @staticmethod
    def _chunk_metadata(chunk: Chunk) -> Dict[str, Any]:
        return {
            "source_document": chunk.source_document,
            "source_path": chunk.source_path,
            "document_type": chunk.document_type.value,
            "customer_name": chunk.customer_name or "",
            "department": chunk.department or "",
            "sheet_name": chunk.sheet_name or "",
        }
    
    def delete_document(self, document_name: str) -> None:
        try:
            self.collection.delete(
                where={"source_document": document_name}
            )

            log_info(
                "vector_document_deleted",
                document=document_name
            )

        except Exception as e:
            log_info(
                "vector_document_delete_failed",
                document=document_name,
                error=str(e)
            )
    def count(self) -> int:
        return self.collection.count()
