"""Conversation history persistence and standalone query rewriting."""

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.models import ChatMessage, Citation, ConversationDetail, ConversationSummary

logger = logging.getLogger(__name__)

REWRITE_SYSTEM_PROMPT = """You are a query rewriting assistant for a document search system.
Given a conversation history and a follow-up question, rewrite the follow-up question into a clear, self-contained standalone search query.
Rules:
- Resolve pronouns ("it", "they", "that", "this section") using the conversation history.
- Do NOT answer the question.
- Do NOT invent facts or document names not present in the conversation.
- If the question is already standalone, return it unchanged.
- Output ONLY the rewritten query text, with no quotes or preamble."""


class ConversationStore:
    """Thread-safe persistent storage for multi-turn conversations."""

    def __init__(self, storage_path: Path) -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conversations: Dict[str, ConversationDetail] = self._load()

    def _load(self) -> Dict[str, ConversationDetail]:
        if not self.storage_path.exists():
            return {}
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            return {
                cid: ConversationDetail.model_validate(payload)
                for cid, payload in raw.items()
            }
        except Exception as exc:
            logger.error("Failed loading conversations (%s): %s", self.storage_path, exc)
            return {}

    def _save(self) -> None:
        serialized = {
            cid: conv.model_dump(mode="json")
            for cid, conv in self._conversations.items()
        }
        self.storage_path.write_text(
            json.dumps(serialized, indent=2), encoding="utf-8"
        )

    def create_conversation(self, title: str = "New Conversation") -> ConversationDetail:
        now = datetime.now(timezone.utc)
        conv = ConversationDetail(
            conversation_id=uuid.uuid4().hex[:12],
            title=title,
            messages=[],
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._conversations[conv.conversation_id] = conv
            self._save()
        return conv

    def get_conversation(self, conversation_id: str) -> Optional[ConversationDetail]:
        with self._lock:
            return self._conversations.get(conversation_id)

    def get_or_create(self, conversation_id: Optional[str]) -> ConversationDetail:
        if conversation_id:
            existing = self.get_conversation(conversation_id)
            if existing is not None:
                return existing
        return self.create_conversation()

    def list_conversations(self) -> List[ConversationSummary]:
        with self._lock:
            summaries = [
                ConversationSummary(
                    conversation_id=c.conversation_id,
                    title=c.title,
                    message_count=len(c.messages),
                    created_at=c.created_at,
                    updated_at=c.updated_at,
                )
                for c in self._conversations.values()
            ]
        return sorted(summaries, key=lambda s: s.updated_at, reverse=True)

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock:
            if conversation_id not in self._conversations:
                return False
            self._conversations.pop(conversation_id)
            self._save()
            return True

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: Optional[List[Citation]] = None,
        standalone_query: Optional[str] = None,
    ) -> ChatMessage:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None:
                conv = self.create_conversation()
                conversation_id = conv.conversation_id

            msg = ChatMessage(
                id=uuid.uuid4().hex[:12],
                role=role,  # type: ignore[arg-type]
                content=content,
                citations=citations or [],
                standalone_query=standalone_query,
            )
            conv.messages.append(msg)
            conv.updated_at = datetime.now(timezone.utc)

            # Set a concise title from the first user message
            if role == "user" and conv.title == "New Conversation":
                snippet = " ".join(content.split())
                conv.title = snippet[:56] + ("..." if len(snippet) > 56 else "")

            self._save()
            return msg


class QueryRewriter:
    """Rewrites ambiguous follow-up questions into standalone retrieval queries."""

    def __init__(
        self,
        groq_api_key: str,
        model_name: str = "openai/gpt-oss-120b",
        max_history_turns: int = 6,
    ) -> None:
        self.groq_api_key = (groq_api_key or "").strip()
        self.model_name = model_name
        self.max_history_turns = max_history_turns

    def _build_llm(self) -> Optional[ChatGroq]:
        if not self.groq_api_key or self.groq_api_key == "your_groq_api_key_here":
            return None
        return ChatGroq(
            api_key=self.groq_api_key,
            model=self.model_name,
            temperature=0.0,
            max_tokens=160,
        )

    @staticmethod
    def format_history(messages: List[ChatMessage], limit: int) -> str:
        recent = messages[-limit:]
        lines = []
        for msg in recent:
            label = "User" if msg.role == "user" else "Assistant"
            text = " ".join(msg.content.split())
            if len(text) > 400:
                text = text[:397] + "..."
            lines.append(f"{label}: {text}")
        return "\n".join(lines)

    async def rewrite(self, question: str, history: List[ChatMessage]) -> str:
        cleaned = question.strip()
        if not history:
            return cleaned

        llm = self._build_llm()
        if llm is None:
            logger.warning("Skipping LLM query rewrite because GROQ_API_KEY is not configured.")
            return cleaned

        history_text = self.format_history(history, self.max_history_turns)
        prompt = (
            f"Conversation History:\n{history_text}\n\n"
            f"Follow-up Question: {cleaned}\n\n"
            "Standalone Search Query:"
        )
        try:
            response = await llm.ainvoke(
                [
                    SystemMessage(content=REWRITE_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
            rewritten = str(response.content).strip().strip('"').strip("'")
            if not rewritten:
                return cleaned
            logger.info("Rewrote query '%s' -> '%s'", cleaned[:60], rewritten[:80])
            return rewritten
        except Exception as exc:
            logger.warning("Query rewrite failed, falling back to original query: %s", exc)
            return cleaned
