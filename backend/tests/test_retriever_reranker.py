"""Tests for ChromaDB semantic retrieval and cross-encoder reranking."""

from app.models import DocumentRecord
from tests.conftest import make_pdf_bytes


def test_retrieval_and_reranking_pipeline(test_services):
    processor = test_services["pdf_processor"]
    embedder = test_services["embedding_service"]
    vector_store = test_services["vector_store"]
    retriever = test_services["retriever"]
    reranker = test_services["reranker"]

    pdf_a = make_pdf_bytes(
        [
            "Quarterly Revenue Report: Q3 revenue grew 28 percent year over year to 42 million dollars.",
            "Employee onboarding checklist includes laptop provisioning and security training.",
        ]
    )
    pdf_b = make_pdf_bytes(
        [
            "Refund Policy: Customers may request a full refund within 30 days of purchase.",
        ]
    )

    for fname, content in [("finance_q3.pdf", pdf_a), ("refund_policy.pdf", pdf_b)]:
        doc_id, fhash, pages, chunks = processor.process_pdf(fname, content)
        vecs = embedder.embed_documents([c.text for c in chunks])
        record = DocumentRecord(
            document_id=doc_id,
            document_name=fname,
            file_hash=fhash,
            file_size_bytes=len(content),
            page_count=pages,
            chunk_count=len(chunks),
        )
        vector_store.add_document(record, chunks, vecs)

    candidates = retriever.retrieve("What is the Q3 revenue growth?", top_k=5)
    assert len(candidates) >= 2

    reranked = reranker.rerank("What is the Q3 revenue growth?", candidates, top_k=2)
    assert len(reranked) == 2
    assert reranked[0].document_name == "finance_q3.pdf"
    assert reranked[0].page_number == 1
    assert "revenue" in reranked[0].text.lower()
    assert 0.0 <= reranked[0].rerank_score <= 1.0


def test_document_scoped_filtering(test_services):
    processor = test_services["pdf_processor"]
    embedder = test_services["embedding_service"]
    vector_store = test_services["vector_store"]
    retriever = test_services["retriever"]

    pdf_a = make_pdf_bytes(["Alpha document discusses solar panel efficiency metrics."])
    pdf_b = make_pdf_bytes(["Beta document discusses wind turbine maintenance schedules."])

    doc_ids = {}
    for fname, content in [("alpha.pdf", pdf_a), ("beta.pdf", pdf_b)]:
        doc_id, fhash, pages, chunks = processor.process_pdf(fname, content)
        vecs = embedder.embed_documents([c.text for c in chunks])
        record = DocumentRecord(
            document_id=doc_id,
            document_name=fname,
            file_hash=fhash,
            file_size_bytes=len(content),
            page_count=pages,
            chunk_count=len(chunks),
        )
        vector_store.add_document(record, chunks, vecs)
        doc_ids[fname] = doc_id

    scoped = retriever.retrieve(
        "energy metrics", top_k=5, document_ids=[doc_ids["beta.pdf"]]
    )
    assert len(scoped) == 1
    assert scoped[0].document_name == "beta.pdf"
