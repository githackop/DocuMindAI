"""Tests for RAG retrieval evaluation metrics (Precision@K, Recall@K, MRR)."""

from app.evaluation import (
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from app.models import DocumentRecord, EvaluationCase
from tests.conftest import make_pdf_bytes


def test_metric_calculations():
    relevances = [False, True, True, False, False]
    assert compute_precision_at_k(relevances, k=5) == 0.4
    assert compute_reciprocal_rank(relevances, k=5) == 0.5


def test_evaluator_end_to_end(test_services):
    processor = test_services["pdf_processor"]
    embedder = test_services["embedding_service"]
    vector_store = test_services["vector_store"]
    evaluator = test_services["evaluator"]

    docs = [
        ("security_whitepaper.pdf", ["AES-256 encryption protects all stored customer backups."]),
        ("travel_policy.pdf", ["Flight bookings require manager approval 14 days in advance."]),
    ]
    for fname, pages in docs:
        content = make_pdf_bytes(pages)
        doc_id, fhash, page_count, chunks = processor.process_pdf(fname, content)
        vecs = embedder.embed_documents([c.text for c in chunks])
        vector_store.add_document(
            DocumentRecord(
                document_id=doc_id,
                document_name=fname,
                file_hash=fhash,
                file_size_bytes=len(content),
                page_count=page_count,
                chunk_count=len(chunks),
            ),
            chunks,
            vecs,
        )

    cases = [
        EvaluationCase(
            question="How are customer backups encrypted?",
            relevant_document_names=["security_whitepaper.pdf"],
            expected_keywords=["AES-256", "encryption"],
        ),
        EvaluationCase(
            question="How far in advance must flight bookings be approved?",
            relevant_document_names=["travel_policy.pdf"],
            expected_keywords=["14 days", "approval"],
        ),
    ]

    report = evaluator.evaluate(cases=cases, top_k=2, use_reranker=True)
    assert report.total_cases == 2
    assert report.mrr == 1.0
    assert report.mean_recall_at_k == 1.0
    assert report.mean_precision_at_k >= 0.5
    assert report.mean_retrieval_relevance > 0.0
