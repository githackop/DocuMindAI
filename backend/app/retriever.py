"""Semantic retrieval module using embeddings and ChromaDB."""

import logging
from dataclasses import dataclass
from typing import List, Optional

from app.embeddings import EmbeddingService
from app.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str
    retrieval_score: float
    rerank_score: float = 0.0

    def to_snippet(self, max_chars: int = 320) -> str:
        collapsed = " ".join(self.text.split())
        if len(collapsed) <= max_chars:
            return collapsed
        return collapsed[: max_chars - 3].rstrip() + "..."


class SemanticRetriever:
    """Retrieves candidate document chunks via dense semantic similarity."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
        default_top_k: int = 15,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        document_ids: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []

        k = top_k if top_k is not None else self.default_top_k
        query_embedding = self.embedding_service.embed_query(cleaned_query)
        raw_results = self.vector_store.query(
            query_embedding=query_embedding,
            top_k=k,
            document_ids=document_ids,
        )

        chunks = [
            RetrievedChunk(
                chunk_id=item["chunk_id"],
                document_id=item["document_id"],
                document_name=item["document_name"],
                page_number=item["page_number"],
                chunk_index=item["chunk_index"],
                text=item["text"],
                retrieval_score=item["retrieval_score"],
            )
            for item in raw_results
        ]
        logger.info(
            "Retrieved %d candidate chunks (requested top_k=%d) for query='%s'",
            len(chunks),
            k,
            cleaned_query[:80],
        )
        return chunks
