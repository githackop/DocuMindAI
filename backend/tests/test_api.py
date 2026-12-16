"""Integration tests for FastAPI endpoints (upload, deduplication, chat, SSE, evaluation)."""

from types import SimpleNamespace
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_pdf_bytes


class _MockStreamingLLM:
    async def ainvoke(self, messages):
        return SimpleNamespace(content="Zero-trust authentication is enforced [Source 1].")

    async def astream(self, messages):
        for chunk in ["Zero-trust ", "authentication ", "is enforced [Source 1]."]:
            yield SimpleNamespace(content=chunk)


def test_full_api_workflow(test_services, monkeypatch):
    app = create_app(settings=test_services["settings"], services=test_services)
    pipeline = test_services["rag_pipeline"]
    monkeypatch.setattr(pipeline, "_build_llm", lambda streaming=True: _MockStreamingLLM())

    with TestClient(app) as client:
        # 1. Health check
        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        assert health_res.json()["document_count"] == 0

        # 2. Upload valid PDF + invalid file in same batch
        valid_pdf = make_pdf_bytes(
            ["Zero-trust authentication requires hardware MFA keys on every login."]
        )
        upload_res = client.post(
            "/api/documents/upload",
            files=[
                ("files", ("security.pdf", valid_pdf, "application/pdf")),
                ("files", ("bad.txt", b"hello", "text/plain")),
            ],
        )
        assert upload_res.status_code == 200
        data = upload_res.json()
        assert data["ingested_count"] == 1
        assert data["error_count"] == 1
        doc_id = data["results"][0]["document"]["document_id"]

        # 3. Duplicate upload check
        dup_res = client.post(
            "/api/documents/upload",
            files=[("files", ("security_copy.pdf", valid_pdf, "application/pdf"))],
        )
        assert dup_res.status_code == 200
        assert dup_res.json()["duplicate_count"] == 1
        assert dup_res.json()["ingested_count"] == 0

        # 4. List documents
        docs_res = client.get("/api/documents")
        assert docs_res.status_code == 200
        assert docs_res.json()["total_documents"] == 1

        # 5. Synchronous chat with verified citations
        chat_res = client.post(
            "/api/chat",
            json={"question": "What does zero-trust authentication require?"},
        )
        assert chat_res.status_code == 200
        chat_json = chat_res.json()
        assert "Zero-trust" in chat_json["answer"]
        assert chat_json["citations"][0]["document_name"] == "security.pdf"
        assert chat_json["citations"][0]["page_number"] == 1
        conv_id = chat_json["conversation_id"]

        # 6. Streaming SSE chat in same conversation
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={
                "question": "Does it require hardware keys?",
                "conversation_id": conv_id,
            },
        ) as sse_res:
            assert sse_res.status_code == 200
            body = "".join(sse_res.iter_text())
            assert "event: citations" in body
            assert "event: token" in body
            assert "event: done" in body

        # 7. Run evaluation endpoint
        eval_res = client.post(
            "/api/evaluate",
            json={
                "top_k": 3,
                "use_reranker": True,
                "cases": [
                    {
                        "question": "hardware MFA keys",
                        "relevant_document_names": ["security.pdf"],
                        "expected_keywords": ["MFA"],
                    }
                ],
            },
        )
        assert eval_res.status_code == 200
        assert eval_res.json()["mrr"] == 1.0

        # 8. Delete document
        del_res = client.delete(f"/api/documents/{doc_id}")
        assert del_res.status_code == 200
        assert client.get("/api/documents").json()["total_documents"] == 0
