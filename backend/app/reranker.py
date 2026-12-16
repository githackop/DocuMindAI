"""Cross-encoder reranking using cross-encoder/ms-marco-MiniLM-L-6-v2."""

import logging
import math
from typing import List, Optional

from sentence_transformers import CrossEncoder

from app.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Reorders retrieved candidate chunks using a cross-encoder relevance model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        default_top_k: int = 5,
    ) -> None:
        self.model_name = model_name
        self.default_top_k = default_top_k
        self._model: Optional[CrossEncoder] = None

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            logger.info("Loading cross-encoder reranker model: %s", self.model_name)
            self._model = CrossEncoder(self.model_name)
        return self._model

    @staticmethod
    def _sigmoid(logit: float) -> float:
        # Clamp to avoid overflow on extreme logits
        clamped = max(-50.0, min(50.0, float(logit)))
        return 1.0 / (1.0 + math.exp(-clamped))

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        if not chunks:
            return []

        k = top_k if top_k is not None else self.default_top_k
        model = self._get_model()
        pairs = [(query, chunk.text) for chunk in chunks]
        raw_scores = model.predict(pairs, show_progress_bar=False)

        scored: List[tuple[float, RetrievedChunk]] = []
        for chunk, raw_score in zip(chunks, raw_scores):
            logit = float(raw_score)
            chunk.rerank_score = round(self._sigmoid(logit), 4)
            scored.append((logit, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        reranked = [item[1] for item in scored[:k]]

        logger.info(
            "Reranked %d candidates -> selected top %d chunks (top score=%.4f)",
            len(chunks),
            len(reranked),
            reranked[0].rerank_score if reranked else 0.0,
        )
        return reranked
