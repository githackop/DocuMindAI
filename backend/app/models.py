"""Pydantic models for DocuMind AI API and internal pipelines."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class DocumentRecord(BaseModel):
    document_id: str
    document_name: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: Literal["ready", "duplicate", "failed"] = "ready"


class UploadFileResult(BaseModel):
    document_name: str
    status: Literal["ingested", "duplicate", "error"]
    message: str
    document: Optional[DocumentRecord] = None


class UploadResponse(BaseModel):
    results: List[UploadFileResult]
    ingested_count: int
    duplicate_count: int
    error_count: int


class DocumentListResponse(BaseModel):
    documents: List[DocumentRecord]
    total_documents: int
    total_chunks: int


class Citation(BaseModel):
    source_number: int
    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    snippet: str
    retrieval_score: float
    rerank_score: float


class ChatMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    citations: List[Citation] = Field(default_factory=list)
    standalone_query: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class ConversationDetail(BaseModel):
    conversation_id: str
    title: str
    messages: List[ChatMessage]
    created_at: datetime
    updated_at: datetime


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    conversation_id: Optional[str] = None
    document_ids: Optional[List[str]] = None


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str
    answer: str
    standalone_query: str
    citations: List[Citation]


class EvaluationCase(BaseModel):
    question: str = Field(..., min_length=1)
    relevant_document_names: List[str] = Field(default_factory=list)
    relevant_chunk_ids: List[str] = Field(default_factory=list)
    expected_keywords: List[str] = Field(default_factory=list)


class EvaluationRequest(BaseModel):
    cases: Optional[List[EvaluationCase]] = None
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool = True


class EvaluationCaseResult(BaseModel):
    question: str
    retrieved_count: int
    relevant_hits: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    retrieval_relevance: float
    retrieved_documents: List[str]
    retrieved_chunk_ids: List[str]


class EvaluationReport(BaseModel):
    top_k: int
    use_reranker: bool
    total_cases: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mrr: float
    mean_retrieval_relevance: float
    cases: List[EvaluationCaseResult]
    extra: Dict[str, Any] = Field(default_factory=dict)
