"""Tests for grounded citations, prompt separation, and streaming RAG pipeline."""

from types import SimpleNamespace
import pytest

from app.models import DocumentRecord
from app.rag_pipeline import RAGPipelineError
from tests.conftest import make_pdf_bytes


class _FakeLLM:
    def __init__(self, text: str = "Refunds are allowed within 30 days [Source 1]."):
        self.text = text
        self.last_messages = None

    async def ainvoke(self, messages):
        self.last_messages = messages
        return SimpleNamespace(content=self.text)

    async def astream(self, messages):
        self.last_messages = messages
        for part in self.text.split(" "):
            yield SimpleNamespace(content=part + " ")


def _ingest_sample_pdf(test_services, fname="policy.pdf", pages=None):
    pages = pages or [
        "Refund Policy: Enterprise customers can request a refund within 30 days of billing."
    ]
    processor = test_services["pdf_processor"]
    embedder = test_services["embedding_service"]
    vector_store = test_services["vector_store"]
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
    return doc_id


@pytest.mark.asyncio
async def test_citations_come_from_retrieved_metadata_only(test_services, monkeypatch):
    _ingest_sample_pdf(
        test_services,
        fname="handbook_2026.pdf",
        pages=[
            "Page one covers company holidays and PTO policy.",
            "Page two covers the 30-day enterprise refund guarantee.",
        ],
    )
    pipeline = test_services["rag_pipeline"]
    fake_llm = _FakeLLM("Enterprise refunds are available for 30 days [Source 1].")
    monkeypatch.setattr(pipeline, "_build_llm", lambda streaming=False: fake_llm)

    res = await pipeline.answer("What is the enterprise refund policy?")

    assert "30 days" in res.answer
    assert len(res.citations) >= 1
    top_citation = res.citations[0]
    assert top_citation.document_name == "handbook_2026.pdf"
    assert top_citation.page_number == 2
    assert "refund" in top_citation.snippet.lower()

    # Ensure conversation history and retrieved document context are clearly separated
    prompt_body = fake_llm.last_messages[1].content
    assert "### Conversation History" in prompt_body
    assert "### Retrieved Document Context" in prompt_body


@pytest.mark.asyncio
async def test_stream_answer_emits_sse_events_and_persists_history(test_services, monkeypatch):
    _ingest_sample_pdf(test_services, fname="guide.pdf", pages=["API rate limit is 120 requests per minute."])
    pipeline = test_services["rag_pipeline"]
    fake_llm = _FakeLLM("The API rate limit is 120 requests per minute [Source 1].")
    monkeypatch.setattr(pipeline, "_build_llm", lambda streaming=True: fake_llm)

    events = []
    async for ev_name, payload in pipeline.stream_answer("What is the API rate limit?"):
        events.append((ev_name, payload))

    event_names = [e[0] for e in events]
    assert "status" in event_names
    assert "citations" in event_names
    assert "token" in event_names
    assert event_names[-1] == "done"

    conv_id = events[-1][1]["conversation_id"]
    stored = test_services["conversation_store"].get_conversation(conv_id)
    assert stored is not None
    assert len(stored.messages) == 2
    assert stored.messages[0].role == "user"
    assert stored.messages[1].role == "assistant"
    assert len(stored.messages[1].citations) >= 1


@pytest.mark.asyncio
async def test_empty_vector_store_raises_helpful_error(test_services):
    pipeline = test_services["rag_pipeline"]
    with pytest.raises(RAGPipelineError, match="No documents have been uploaded"):
        await pipeline.answer("Hello?")
