"""FastAPI application entrypoint and HTTP/SSE API routes for DocuMind AI."""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import Settings, get_settings, setup_logging
from app.conversation import ConversationStore, QueryRewriter
from app.embeddings import EmbeddingService
from app.evaluation import RAGEvaluator, build_default_cases_from_store
from app.models import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationSummary,
    DocumentListResponse,
    DocumentRecord,
    EvaluationReport,
    EvaluationRequest,
    UploadFileResult,
    UploadResponse,
)
from app.pdf_processor import PDFProcessor, PDFValidationError
from app.rag_pipeline import RAGPipeline, RAGPipelineError
from app.reranker import CrossEncoderReranker
from app.retriever import SemanticRetriever
from app.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


def build_services(settings: Settings) -> dict:
    """Instantiate all modular RAG services from settings."""
    settings.ensure_directories()
    pdf_processor = PDFProcessor(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        max_file_size_bytes=settings.max_file_size_bytes,
    )
    embedding_service = EmbeddingService(model_name=settings.embedding_model)
    vector_store = VectorStoreService(
        persist_dir=settings.chroma_persist_dir,
        registry_path=settings.registry_path,
    )
    retriever = SemanticRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
        default_top_k=settings.retrieval_top_k,
    )
    reranker = CrossEncoderReranker(
        model_name=settings.reranker_model,
        default_top_k=settings.rerank_top_k,
    )
    conversation_store = ConversationStore(storage_path=settings.conversations_path)
    query_rewriter = QueryRewriter(
        groq_api_key=settings.groq_api_key,
        model_name=settings.groq_model,
    )
    rag_pipeline = RAGPipeline(
        settings=settings,
        vector_store=vector_store,
        retriever=retriever,
        reranker=reranker,
        conversation_store=conversation_store,
        query_rewriter=query_rewriter,
    )
    evaluator = RAGEvaluator(
        retriever=retriever,
        reranker=reranker,
        candidate_k=settings.retrieval_top_k,
    )
    return {
        "settings": settings,
        "pdf_processor": pdf_processor,
        "embedding_service": embedding_service,
        "vector_store": vector_store,
        "retriever": retriever,
        "reranker": reranker,
        "conversation_store": conversation_store,
        "query_rewriter": query_rewriter,
        "rag_pipeline": rag_pipeline,
        "evaluator": evaluator,
    }


def create_app(settings: Settings | None = None, services: dict | None = None) -> FastAPI:
    app_settings = settings or get_settings()
    setup_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if services is not None:
            for key, value in services.items():
                setattr(app_instance.state, key, value)
        else:
            built = build_services(app_settings)
            for key, value in built.items():
                setattr(app_instance.state, key, value)
        logger.info("DocuMind AI backend started (model=%s)", app_settings.groq_model)
        yield
        logger.info("DocuMind AI backend shutting down")

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="Production-oriented multi-document RAG assistant powered by Groq, LangChain, ChromaDB, and Cross-Encoder reranking.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal server error occurred."},
        )

    @app.get("/")
    async def root(request: Request):
        s: Settings = request.app.state.settings
        return {
            "app": s.app_name,
            "version": s.app_version,
            "status": "running",
            "docs": "/docs",
            "health": "/api/health",
        }

    @app.get("/api/health")
    async def health(request: Request):
        s: Settings = request.app.state.settings
        vs: VectorStoreService = request.app.state.vector_store
        return {
            "status": "ok",
            "app_name": s.app_name,
            "version": s.app_version,
            "groq_configured": s.has_valid_groq_key,
            "groq_model": s.groq_model,
            "embedding_model": s.embedding_model,
            "reranker_model": s.reranker_model,
            "document_count": len(vs.list_documents()),
            "chunk_count": vs.count_chunks(),
        }

    @app.post("/api/documents/upload", response_model=UploadResponse)
    async def upload_documents(
        request: Request,
        files: List[UploadFile] = File(...),
    ):
        if not files:
            raise HTTPException(status_code=400, detail="No files provided.")

        processor: PDFProcessor = request.app.state.pdf_processor
        embedder: EmbeddingService = request.app.state.embedding_service
        vector_store: VectorStoreService = request.app.state.vector_store
        s: Settings = request.app.state.settings

        results: List[UploadFileResult] = []
        ingested_count = 0
        duplicate_count = 0
        error_count = 0

        for upload in files:
            raw_name = upload.filename or "document.pdf"
            try:
                content = await upload.read()
                safe_name = processor.validate_pdf(raw_name, content)
                file_hash = processor.compute_hash(content)

                existing = vector_store.find_by_hash(file_hash)
                if existing is not None:
                    duplicate_count += 1
                    results.append(
                        UploadFileResult(
                            document_name=safe_name,
                            status="duplicate",
                            message=f"Duplicate of already indexed '{existing.document_name}'.",
                            document=existing,
                        )
                    )
                    continue

                document_id, file_hash, page_count, chunks = processor.process_pdf(
                    safe_name, content
                )
                embeddings = embedder.embed_documents([c.text for c in chunks])

                saved_pdf_path: Path = s.upload_dir / f"{document_id}.pdf"
                saved_pdf_path.write_bytes(content)

                record = DocumentRecord(
                    document_id=document_id,
                    document_name=safe_name,
                    file_hash=file_hash,
                    file_size_bytes=len(content),
                    page_count=page_count,
                    chunk_count=len(chunks),
                    status="ready",
                )
                vector_store.add_document(record=record, chunks=chunks, embeddings=embeddings)

                ingested_count += 1
                results.append(
                    UploadFileResult(
                        document_name=safe_name,
                        status="ingested",
                        message=f"Indexed {page_count} pages ({len(chunks)} chunks).",
                        document=record,
                    )
                )
            except PDFValidationError as exc:
                error_count += 1
                logger.warning("PDF validation failed for '%s': %s", raw_name, exc)
                results.append(
                    UploadFileResult(
                        document_name=raw_name,
                        status="error",
                        message=str(exc),
                    )
                )
            except Exception as exc:
                error_count += 1
                logger.exception("Unexpected error processing '%s': %s", raw_name, exc)
                results.append(
                    UploadFileResult(
                        document_name=raw_name,
                        status="error",
                        message=f"Failed to index '{raw_name}': {exc}",
                    )
                )
            finally:
                await upload.close()

        return UploadResponse(
            results=results,
            ingested_count=ingested_count,
            duplicate_count=duplicate_count,
            error_count=error_count,
        )

    @app.get("/api/documents", response_model=DocumentListResponse)
    async def list_documents(request: Request):
        vector_store: VectorStoreService = request.app.state.vector_store
        docs = vector_store.list_documents()
        return DocumentListResponse(
            documents=docs,
            total_documents=len(docs),
            total_chunks=vector_store.count_chunks(),
        )

    @app.delete("/api/documents/{document_id}")
    async def delete_document(request: Request, document_id: str):
        vector_store: VectorStoreService = request.app.state.vector_store
        s: Settings = request.app.state.settings
        deleted = vector_store.delete_document(document_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        pdf_path = s.upload_dir / f"{document_id}.pdf"
        if pdf_path.exists():
            pdf_path.unlink(missing_ok=True)
        return {"status": "deleted", "document_id": document_id}

    @app.get("/api/conversations", response_model=List[ConversationSummary])
    async def list_conversations(request: Request):
        store: ConversationStore = request.app.state.conversation_store
        return store.list_conversations()

    @app.post("/api/conversations", response_model=ConversationDetail)
    async def create_conversation(request: Request):
        store: ConversationStore = request.app.state.conversation_store
        return store.create_conversation()

    @app.get("/api/conversations/{conversation_id}", response_model=ConversationDetail)
    async def get_conversation(request: Request, conversation_id: str):
        store: ConversationStore = request.app.state.conversation_store
        conv = store.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return conv

    @app.delete("/api/conversations/{conversation_id}")
    async def delete_conversation(request: Request, conversation_id: str):
        store: ConversationStore = request.app.state.conversation_store
        if not store.delete_conversation(conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"status": "deleted", "conversation_id": conversation_id}

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(request: Request, body: ChatRequest):
        pipeline: RAGPipeline = request.app.state.rag_pipeline
        try:
            return await pipeline.answer(
                question=body.question,
                conversation_id=body.conversation_id,
                document_ids=body.document_ids,
            )
        except RAGPipelineError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Chat endpoint error: %s", exc)
            raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}") from exc

    @app.post("/api/chat/stream")
    async def chat_stream(request: Request, body: ChatRequest):
        pipeline: RAGPipeline = request.app.state.rag_pipeline

        async def event_generator():
            try:
                async for event_name, payload in pipeline.stream_answer(
                    question=body.question,
                    conversation_id=body.conversation_id,
                    document_ids=body.document_ids,
                ):
                    if await request.is_disconnected():
                        logger.info("Client disconnected during SSE stream")
                        break
                    yield f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"
            except Exception as exc:
                logger.exception("SSE generator error: %s", exc)
                yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/evaluate", response_model=EvaluationReport)
    async def run_evaluation(request: Request, body: EvaluationRequest):
        evaluator: RAGEvaluator = request.app.state.evaluator
        vector_store: VectorStoreService = request.app.state.vector_store

        if vector_store.count_chunks() == 0:
            raise HTTPException(
                status_code=400,
                detail="Cannot run evaluation with 0 indexed documents. Upload PDFs first.",
            )

        cases = body.cases or build_default_cases_from_store(vector_store)
        if not cases:
            raise HTTPException(
                status_code=400,
                detail="No evaluation cases provided or generated.",
            )

        return evaluator.evaluate(
            cases=cases,
            top_k=body.top_k,
            use_reranker=body.use_reranker,
        )

    return app


app = create_app()
