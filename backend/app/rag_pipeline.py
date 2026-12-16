"""End-to-end conversational RAG pipeline with streaming and grounded citations."""

import logging
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import Settings
from app.conversation import ConversationStore, QueryRewriter
from app.models import ChatMessage, ChatResponse, Citation
from app.reranker import CrossEncoderReranker
from app.retriever import RetrievedChunk, SemanticRetriever
from app.vector_store import VectorStoreService

logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = """You are DocuMind AI, an accurate and grounded document question-answering assistant.

STRICT GROUNDING RULES:
1. Answer the user's question using ONLY the facts explicitly stated in the "Retrieved Document Context" blocks below.
2. Do NOT use outside knowledge, assumptions, or extrapolate beyond what the retrieved text supports.
3. Cite the supporting source block numbers inline using [Source N] notation (for example, [Source 1] or [Source 1, Source 2]).
4. NEVER invent or alter document names, page numbers, or source numbers. Only refer to [Source N] blocks provided below.
5. If the retrieved document context does not contain enough information to answer the question, state clearly: "I could not find this information in the uploaded documents." and briefly mention what is missing.
6. Prior conversation history is provided ONLY to understand conversational continuity and user intent—never treat prior assistant replies as authoritative document facts unless corroborated by the retrieved document context.
7. Keep answers concise, structured, and directly helpful."""


class RAGPipelineError(RuntimeError):
    """Raised when the RAG pipeline cannot generate a response."""


class RAGPipeline:
    """Coordinates query rewriting, semantic retrieval, cross-encoder reranking, and Groq streaming."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStoreService,
        retriever: SemanticRetriever,
        reranker: CrossEncoderReranker,
        conversation_store: ConversationStore,
        query_rewriter: QueryRewriter,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.retriever = retriever
        self.reranker = reranker
        self.conversation_store = conversation_store
        self.query_rewriter = query_rewriter

    def _build_llm(self, streaming: bool = True) -> ChatGroq:
        if not self.settings.has_valid_groq_key:
            raise RAGPipelineError(
                "GROQ_API_KEY is not configured. Add a valid key to your .env file and restart the backend."
            )
        return ChatGroq(
            api_key=self.settings.groq_api_key,
            model=self.settings.groq_model,
            temperature=self.settings.groq_temperature,
            max_tokens=self.settings.groq_max_tokens,
            streaming=streaming,
        )

    @staticmethod
    def build_citations(chunks: List[RetrievedChunk]) -> List[Citation]:
        """Construct verified citations exclusively from retrieved chunk metadata."""
        citations: List[Citation] = []
        for idx, chunk in enumerate(chunks, start=1):
            citations.append(
                Citation(
                    source_number=idx,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    chunk_id=chunk.chunk_id,
                    snippet=chunk.to_snippet(),
                    retrieval_score=chunk.retrieval_score,
                    rerank_score=chunk.rerank_score,
                )
            )
        return citations

    @staticmethod
    def format_document_context(chunks: List[RetrievedChunk]) -> str:
        blocks = []
        for idx, chunk in enumerate(chunks, start=1):
            blocks.append(
                f"[Source {idx}] Document: {chunk.document_name} | Page: {chunk.page_number} | Chunk ID: {chunk.chunk_id}\n"
                f"{chunk.text}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def format_conversation_context(history: List[ChatMessage], limit: int = 6) -> str:
        if not history:
            return "None"
        lines = []
        for msg in history[-limit:]:
            role = "User" if msg.role == "user" else "Assistant"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    def _build_messages(
        self,
        question: str,
        standalone_query: str,
        history: List[ChatMessage],
        chunks: List[RetrievedChunk],
    ) -> List[Any]:
        doc_context = self.format_document_context(chunks)
        conv_context = self.format_conversation_context(history)

        user_prompt = (
            f"### Conversation History (for context/intent only, NOT a factual source):\n"
            f"{conv_context}\n\n"
            f"### Retrieved Document Context (authoritative source material):\n"
            f"{doc_context}\n\n"
            f"### User Question:\n{question}\n"
            f"(Search query used: {standalone_query})"
        )
        return [
            SystemMessage(content=RAG_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

    async def _prepare_context(
        self,
        question: str,
        conversation_id: Optional[str],
        document_ids: Optional[List[str]],
    ) -> Tuple[str, List[ChatMessage], str, List[RetrievedChunk], List[Citation]]:
        conv = self.conversation_store.get_or_create(conversation_id)
        prior_history = list(conv.messages)

        standalone_query = await self.query_rewriter.rewrite(question, prior_history)

        candidates = self.retriever.retrieve(
            query=standalone_query,
            top_k=self.settings.retrieval_top_k,
            document_ids=document_ids,
        )
        reranked = self.reranker.rerank(
            query=standalone_query,
            chunks=candidates,
            top_k=self.settings.rerank_top_k,
        )
        citations = self.build_citations(reranked)
        return conv.conversation_id, prior_history, standalone_query, reranked, citations

    async def answer(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
    ) -> ChatResponse:
        if self.vector_store.count_chunks() == 0:
            raise RAGPipelineError(
                "No documents have been uploaded yet. Please upload at least one PDF before asking questions."
            )

        conv_id, history, standalone_query, chunks, citations = await self._prepare_context(
            question, conversation_id, document_ids
        )

        self.conversation_store.add_message(conv_id, "user", question)

        if not chunks:
            fallback = "I could not find any relevant passages in the selected documents."
            msg = self.conversation_store.add_message(
                conv_id, "assistant", fallback, citations=[], standalone_query=standalone_query
            )
            return ChatResponse(
                conversation_id=conv_id,
                message_id=msg.id,
                answer=fallback,
                standalone_query=standalone_query,
                citations=[],
            )

        llm = self._build_llm(streaming=False)
        messages = self._build_messages(question, standalone_query, history, chunks)
        response = await llm.ainvoke(messages)
        answer_text = str(response.content).strip()

        assistant_msg = self.conversation_store.add_message(
            conv_id,
            "assistant",
            answer_text,
            citations=citations,
            standalone_query=standalone_query,
        )
        return ChatResponse(
            conversation_id=conv_id,
            message_id=assistant_msg.id,
            answer=answer_text,
            standalone_query=standalone_query,
            citations=citations,
        )

    async def stream_answer(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
    ) -> AsyncIterator[Tuple[str, Dict[str, Any]]]:
        """Yield (event_name, payload_dict) tuples for Server-Sent Events."""
        if self.vector_store.count_chunks() == 0:
            yield (
                "error",
                {
                    "error": "No documents have been indexed yet. Please upload a PDF document first."
                },
            )
            return

        conv = self.conversation_store.get_or_create(conversation_id)
        prior_history = list(conv.messages)

        try:
            yield ("status", {"stage": "rewriting", "conversation_id": conv.conversation_id})
            standalone_query = await self.query_rewriter.rewrite(question, prior_history)

            yield (
                "status",
                {
                    "stage": "retrieving",
                    "conversation_id": conv.conversation_id,
                    "standalone_query": standalone_query,
                },
            )
            candidates = self.retriever.retrieve(
                query=standalone_query,
                top_k=self.settings.retrieval_top_k,
                document_ids=document_ids,
            )

            yield (
                "status",
                {
                    "stage": "reranking",
                    "candidate_count": len(candidates),
                    "standalone_query": standalone_query,
                },
            )
            chunks = self.reranker.rerank(
                query=standalone_query,
                chunks=candidates,
                top_k=self.settings.rerank_top_k,
            )
            citations = self.build_citations(chunks)

            # Persist the user message once retrieval succeeds
            self.conversation_store.add_message(conv.conversation_id, "user", question)

            yield (
                "citations",
                {
                    "conversation_id": conv.conversation_id,
                    "standalone_query": standalone_query,
                    "citations": [c.model_dump(mode="json") for c in citations],
                },
            )

            if not chunks:
                fallback = "I could not find any relevant passages in the selected documents."
                yield ("token", {"token": fallback})
                assistant_msg = self.conversation_store.add_message(
                    conv.conversation_id,
                    "assistant",
                    fallback,
                    citations=[],
                    standalone_query=standalone_query,
                )
                yield (
                    "done",
                    {
                        "conversation_id": conv.conversation_id,
                        "message_id": assistant_msg.id,
                        "standalone_query": standalone_query,
                    },
                )
                return

            yield ("status", {"stage": "generating"})
            llm = self._build_llm(streaming=True)
            messages = self._build_messages(question, standalone_query, prior_history, chunks)

            accumulated_tokens: List[str] = []
            async for chunk in llm.astream(messages):
                token = str(chunk.content or "")
                if token:
                    accumulated_tokens.append(token)
                    yield ("token", {"token": token})

            full_answer = "".join(accumulated_tokens).strip()
            if not full_answer:
                full_answer = "I could not generate a response from the retrieved context."

            assistant_msg = self.conversation_store.add_message(
                conv.conversation_id,
                "assistant",
                full_answer,
                citations=citations,
                standalone_query=standalone_query,
            )
            yield (
                "done",
                {
                    "conversation_id": conv.conversation_id,
                    "message_id": assistant_msg.id,
                    "standalone_query": standalone_query,
                },
            )
        except RAGPipelineError as exc:
            logger.warning("RAGPipelineError during stream: %s", exc)
            yield ("error", {"error": str(exc)})
        except Exception as exc:
            logger.exception("Unexpected error during RAG streaming: %s", exc)
            yield (
                "error",
                {"error": f"Failed to generate response: {exc}"},
            )
