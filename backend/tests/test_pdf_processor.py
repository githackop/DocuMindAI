"""Tests for PDF validation, extraction, chunking, and metadata preservation."""

import pytest

from app.pdf_processor import PDFProcessor, PDFValidationError
from tests.conftest import make_pdf_bytes


def test_process_multipage_pdf_preserves_metadata():
    pdf_bytes = make_pdf_bytes(
        [
            "DocuMind AI architecture uses FastAPI and ChromaDB for vector search.",
            "Cross-encoder reranking improves precision on retrieved PDF pages.",
        ]
    )
    processor = PDFProcessor(chunk_size=200, chunk_overlap=30)
    doc_id, file_hash, page_count, chunks = processor.process_pdf(
        "architecture_guide.pdf", pdf_bytes
    )

    assert len(doc_id) == 16
    assert len(file_hash) == 64
    assert page_count == 2
    assert len(chunks) >= 2

    pages_seen = {c.page_number for c in chunks}
    assert pages_seen == {1, 2}
    for chunk in chunks:
        assert chunk.document_name == "architecture_guide.pdf"
        assert chunk.document_id == doc_id
        assert chunk.chunk_id.startswith(f"{doc_id}_p{chunk.page_number}_c")
        meta = chunk.to_metadata()
        assert meta["document_name"] == "architecture_guide.pdf"
        assert meta["page_number"] in (1, 2)
        assert meta["chunk_id"] == chunk.chunk_id


def test_reject_non_pdf_extension():
    processor = PDFProcessor()
    with pytest.raises(PDFValidationError, match="Only .pdf"):
        processor.validate_pdf("notes.txt", b"%PDF-1.4 fake")


def test_reject_empty_bytes():
    processor = PDFProcessor()
    with pytest.raises(PDFValidationError, match="empty"):
        processor.validate_pdf("empty.pdf", b"")


def test_reject_oversized_pdf():
    processor = PDFProcessor(max_file_size_bytes=100)
    with pytest.raises(PDFValidationError, match="exceeds"):
        processor.validate_pdf("large.pdf", b"%PDF-1.4" + b"a" * 200)


def test_reject_corrupted_pdf():
    processor = PDFProcessor()
    with pytest.raises(PDFValidationError):
        processor.process_pdf("corrupt.pdf", b"%PDF-1.4\nnot valid pdf objects")


def test_reject_textless_pdf():
    # Valid PDF structure with an empty page stream
    pdf_bytes = make_pdf_bytes([""])
    processor = PDFProcessor()
    with pytest.raises(PDFValidationError, match="No extractable text"):
        processor.process_pdf("blank.pdf", pdf_bytes)
