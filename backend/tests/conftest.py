"""Shared pytest fixtures and minimal valid PDF generator for DocuMind AI tests."""

import hashlib
import math
from pathlib import Path
from typing import Dict, List, Sequence

import pytest

from app.config import Settings
from app.conversation import ConversationStore, QueryRewriter
from app.evaluation import RAGEvaluator
from app.pdf_processor import PDFProcessor
from app.rag_pipeline import RAGPipeline
from app.reranker import CrossEncoderReranker
from app.retriever import RetrievedChunk, SemanticRetriever
from app.vector_store import VectorStoreService


def make_pdf_bytes(pages_text: List[str]) -> bytes:
    """Create a valid, multi-page PDF document in memory with extractable text."""
    objects: List[bytes] = []

    # 1: Catalog, 2: Pages, 3: Helvetica Font
    # Per page i (0-indexed): Content stream obj, Page obj
    page_obj_ids: List[int] = []
    next_id = 4
    page_entries: List[tuple[int, int, str]] = []
    for text in pages_text:
        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)
        page_entries.append((content_id, page_id, text))

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >>\nendobj\n".encode(
            "latin-1"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for content_id, page_id, text in page_entries:
        # Escape PDF string special chars
        escaped = (
            text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        )
        lines = escaped.splitlines() or [""]
        stream_commands = ["BT", "/F1 12 Tf", "72 720 Td"]
        for idx, line in enumerate(lines):
            if idx > 0:
                stream_commands.append("0 -16 Td")
            stream_commands.append(f"({line}) Tj")
        stream_commands.append("ET")
        stream_bytes = "\n".join(stream_commands).encode("latin-1", errors="replace")

        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode(
                "latin-1"
            )
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n".encode(
                "latin-1"
            )
        )

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets: List[int] = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    body.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(body)


class DeterministicEmbeddingService:
    """Fast, deterministic bag-of-words hash embedder for unit & API tests."""

    DIM = 64

    def _encode(self, text: str) -> List[float]:
        vec = [0.0] * self.DIM
        words = [w.strip(".,!?;:\"'()[]").lower() for w in text.split()]
        for word in words:
            if not word:
                continue
            digest = hashlib.md5(word.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.DIM
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        return self._encode(query)


class DeterministicReranker(CrossEncoderReranker):
    """Deterministic lexical-overlap reranker for fast offline testing."""

    def __init__(self, default_top_k: int = 5) -> None:
        super().__init__(model_name="stub-reranker", default_top_k=default_top_k)

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int | None = None,
    ) -> List[RetrievedChunk]:
        if not chunks:
            return []
        k = top_k if top_k is not None else self.default_top_k
        q_terms = {w.strip(".,?!").lower() for w in query.split() if len(w) > 2}

        scored: List[tuple[float, RetrievedChunk]] = []
        for chunk in chunks:
            c_terms = {w.strip(".,?!").lower() for w in chunk.text.split()}
            overlap = len(q_terms & c_terms)
            raw_score = overlap * 2.0 + chunk.retrieval_score
            chunk.rerank_score = round(self._sigmoid(raw_score - 1.0), 4)
            scored.append((raw_score, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in scored[:k]]


@pytest.fixture
def temp_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        GROQ_API_KEY="test-fake-groq-key",
        GROQ_MODEL="llama-3.3-70b-versatile",
        DATA_DIR=data_dir,
        CHROMA_PERSIST_DIR=data_dir / "chroma",
        UPLOAD_DIR=data_dir / "uploads",
        CHUNK_SIZE=400,
        CHUNK_OVERLAP=50,
        RETRIEVAL_TOP_K=10,
        RERANK_TOP_K=3,
    )


@pytest.fixture
def test_services(temp_settings: Settings) -> Dict[str, object]:
    temp_settings.ensure_directories()
    processor = PDFProcessor(
        chunk_size=temp_settings.chunk_size,
        chunk_overlap=temp_settings.chunk_overlap,
        max_file_size_bytes=temp_settings.max_file_size_bytes,
    )
    embedder = DeterministicEmbeddingService()
    vector_store = VectorStoreService(
        persist_dir=temp_settings.chroma_persist_dir,
        registry_path=temp_settings.registry_path,
        collection_name="test_documind_chunks",
    )
    retriever = SemanticRetriever(
        embedding_service=embedder,  # type: ignore[arg-type]
        vector_store=vector_store,
        default_top_k=temp_settings.retrieval_top_k,
    )
    reranker = DeterministicReranker(default_top_k=temp_settings.rerank_top_k)
    conv_store = ConversationStore(storage_path=temp_settings.conversations_path)
    rewriter = QueryRewriter(groq_api_key="", model_name=temp_settings.groq_model)
    pipeline = RAGPipeline(
        settings=temp_settings,
        vector_store=vector_store,
        retriever=retriever,
        reranker=reranker,
        conversation_store=conv_store,
        query_rewriter=rewriter,
    )
    evaluator = RAGEvaluator(
        retriever=retriever,
        reranker=reranker,
        candidate_k=temp_settings.retrieval_top_k,
    )
    return {
        "settings": temp_settings,
        "pdf_processor": processor,
        "embedding_service": embedder,
        "vector_store": vector_store,
        "retriever": retriever,
        "reranker": reranker,
        "conversation_store": conv_store,
        "query_rewriter": rewriter,
        "rag_pipeline": pipeline,
        "evaluator": evaluator,
    }
