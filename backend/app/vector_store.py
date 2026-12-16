"""ChromaDB vector store and persistent document registry operations."""

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb

from app.models import DocumentRecord
from app.pdf_processor import DocumentChunk

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Manages ChromaDB collection storage and document deduplication metadata."""

    COLLECTION_NAME = "documind_chunks"

    def __init__(
        self,
        persist_dir: Path,
        registry_path: Path,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.registry_path = Path(registry_path)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=chromadb.config.Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._documents: Dict[str, DocumentRecord] = self._load_registry()

    def _load_registry(self) -> Dict[str, DocumentRecord]:
        if not self.registry_path.exists():
            return {}
        try:
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            return {
                doc_id: DocumentRecord.model_validate(payload)
                for doc_id, payload in raw.items()
            }
        except Exception as exc:
            logger.error("Failed loading document registry (%s): %s", self.registry_path, exc)
            return {}

    def _save_registry(self) -> None:
        serialized = {
            doc_id: record.model_dump(mode="json")
            for doc_id, record in self._documents.items()
        }
        self.registry_path.write_text(
            json.dumps(serialized, indent=2), encoding="utf-8"
        )

    def find_by_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        with self._lock:
            for doc in self._documents.values():
                if doc.file_hash == file_hash:
                    return doc
            return None

    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        with self._lock:
            return self._documents.get(document_id)

    def list_documents(self) -> List[DocumentRecord]:
        with self._lock:
            return sorted(
                self._documents.values(),
                key=lambda d: d.uploaded_at,
                reverse=True,
            )

    def count_chunks(self) -> int:
        with self._lock:
            return self._collection.count()

    def add_document(
        self,
        record: DocumentRecord,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")
        with self._lock:
            if record.document_id in self._documents or self.find_by_hash(record.file_hash):
                raise ValueError(f"Duplicate document: {record.document_name}")

            ids = [c.chunk_id for c in chunks]
            documents = [c.text for c in chunks]
            metadatas = [c.to_metadata() for c in chunks]

            # Add in batches to avoid SQLite/Chroma batch limits on large PDFs
            batch_size = 200
            for start in range(0, len(ids), batch_size):
                end = start + batch_size
                self._collection.add(
                    ids=ids[start:end],
                    documents=documents[start:end],
                    metadatas=metadatas[start:end],
                    embeddings=embeddings[start:end],
                )

            self._documents[record.document_id] = record
            self._save_registry()
            logger.info(
                "Stored %d chunks for '%s' (id=%s)",
                len(chunks),
                record.document_name,
                record.document_id,
            )

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            if document_id not in self._documents:
                return False
            self._collection.delete(where={"document_id": document_id})
            removed = self._documents.pop(document_id)
            self._save_registry()
            logger.info("Deleted document '%s' (id=%s)", removed.document_name, document_id)
            return True

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 15,
        document_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Query ChromaDB and return normalized candidate chunk dicts."""
        with self._lock:
            total = self._collection.count()
            if total == 0:
                return []

            where_filter: Optional[Dict[str, Any]] = None
            if document_ids:
                unique_ids = list(dict.fromkeys(document_ids))
                if len(unique_ids) == 1:
                    where_filter = {"document_id": unique_ids[0]}
                else:
                    where_filter = {"document_id": {"$in": unique_ids}}

            n_results = min(max(top_k, 1), total)
            result = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )

            ids = (result.get("ids") or [[]])[0]
            docs = (result.get("documents") or [[]])[0]
            metas = (result.get("metadatas") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]

            candidates: List[Dict[str, Any]] = []
            for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
                # Cosine distance in Chroma is in [0, 2]; convert to similarity in [-1, 1]
                similarity = max(0.0, min(1.0, 1.0 - float(distance)))
                candidates.append(
                    {
                        "chunk_id": meta.get("chunk_id", chunk_id),
                        "document_id": meta.get("document_id", ""),
                        "document_name": meta.get("document_name", "Unknown.pdf"),
                        "page_number": int(meta.get("page_number", 1)),
                        "chunk_index": int(meta.get("chunk_index", 0)),
                        "text": text,
                        "retrieval_score": round(similarity, 4),
                    }
                )
            return candidates
