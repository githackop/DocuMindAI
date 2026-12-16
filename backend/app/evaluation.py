"""Retrieval evaluation module (Precision@K, Recall@K, MRR, and Retrieval Relevance)."""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Optional, Set

from app.config import get_settings
from app.embeddings import EmbeddingService
from app.models import EvaluationCase, EvaluationCaseResult, EvaluationReport
from app.reranker import CrossEncoderReranker
from app.retriever import RetrievedChunk, SemanticRetriever
from app.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


def _chunk_is_relevant(chunk: RetrievedChunk, case: EvaluationCase) -> bool:
    """Determine if a retrieved chunk satisfies the evaluation case relevance criteria."""
    if case.relevant_chunk_ids and chunk.chunk_id in case.relevant_chunk_ids:
        return True

    doc_match = True
    if case.relevant_document_names:
        normalized_targets = {name.lower() for name in case.relevant_document_names}
        doc_match = chunk.document_name.lower() in normalized_targets

    if case.expected_keywords:
        lowered_text = chunk.text.lower()
        keyword_hit = any(kw.lower() in lowered_text for kw in case.expected_keywords)
        return doc_match and keyword_hit

    if case.relevant_document_names:
        return doc_match

    return False


def compute_precision_at_k(relevances: List[bool], k: int) -> float:
    if k <= 0 or not relevances:
        return 0.0
    window = relevances[:k]
    return round(sum(1 for rel in window if rel) / len(window), 4)


def compute_recall_at_k(
    retrieved_chunks: List[RetrievedChunk],
    relevances: List[bool],
    case: EvaluationCase,
    k: int,
) -> float:
    window_chunks = retrieved_chunks[:k]
    window_rels = relevances[:k]
    if not window_chunks:
        return 0.0

    if case.relevant_chunk_ids:
        target_ids = set(case.relevant_chunk_ids)
        found_ids = {c.chunk_id for c in window_chunks if c.chunk_id in target_ids}
        return round(len(found_ids) / len(target_ids), 4)

    if case.expected_keywords:
        relevant_texts = [
            c.text.lower() for c, rel in zip(window_chunks, window_rels) if rel
        ]
        if not relevant_texts:
            return 0.0
        matched_keywords = sum(
            1
            for kw in case.expected_keywords
            if any(kw.lower() in txt for txt in relevant_texts)
        )
        return round(matched_keywords / len(case.expected_keywords), 4)

    if case.relevant_document_names:
        target_docs = {d.lower() for d in case.relevant_document_names}
        found_docs: Set[str] = {
            c.document_name.lower()
            for c, rel in zip(window_chunks, window_rels)
            if rel and c.document_name.lower() in target_docs
        }
        return round(len(found_docs) / len(target_docs), 4)

    return 0.0


def compute_reciprocal_rank(relevances: List[bool], k: int) -> float:
    for rank, rel in enumerate(relevances[:k], start=1):
        if rel:
            return round(1.0 / rank, 4)
    return 0.0


class RAGEvaluator:
    """Evaluates retrieval and reranking quality across test questions."""

    def __init__(
        self,
        retriever: SemanticRetriever,
        reranker: Optional[CrossEncoderReranker] = None,
        candidate_k: int = 15,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    def evaluate_case(
        self,
        case: EvaluationCase,
        top_k: int = 5,
        use_reranker: bool = True,
    ) -> EvaluationCaseResult:
        fetch_k = max(self.candidate_k, top_k) if (use_reranker and self.reranker) else top_k
        candidates = self.retriever.retrieve(query=case.question, top_k=fetch_k)

        if use_reranker and self.reranker is not None and candidates:
            ranked = self.reranker.rerank(query=case.question, chunks=candidates, top_k=top_k)
            scores = [c.rerank_score for c in ranked]
        else:
            ranked = candidates[:top_k]
            scores = [c.retrieval_score for c in ranked]

        relevances = [_chunk_is_relevant(chunk, case) for chunk in ranked]
        precision = compute_precision_at_k(relevances, top_k)
        recall = compute_recall_at_k(ranked, relevances, case, top_k)
        rr = compute_reciprocal_rank(relevances, top_k)
        avg_relevance = round(sum(scores) / len(scores), 4) if scores else 0.0

        return EvaluationCaseResult(
            question=case.question,
            retrieved_count=len(ranked),
            relevant_hits=sum(1 for rel in relevances if rel),
            precision_at_k=precision,
            recall_at_k=recall,
            reciprocal_rank=rr,
            retrieval_relevance=avg_relevance,
            retrieved_documents=[f"{c.document_name} (p.{c.page_number})" for c in ranked],
            retrieved_chunk_ids=[c.chunk_id for c in ranked],
        )

    def evaluate(
        self,
        cases: List[EvaluationCase],
        top_k: int = 5,
        use_reranker: bool = True,
    ) -> EvaluationReport:
        if not cases:
            return EvaluationReport(
                top_k=top_k,
                use_reranker=use_reranker,
                total_cases=0,
                mean_precision_at_k=0.0,
                mean_recall_at_k=0.0,
                mrr=0.0,
                mean_retrieval_relevance=0.0,
                cases=[],
            )

        results = [
            self.evaluate_case(case, top_k=top_k, use_reranker=use_reranker)
            for case in cases
        ]
        n = len(results)
        return EvaluationReport(
            top_k=top_k,
            use_reranker=use_reranker,
            total_cases=n,
            mean_precision_at_k=round(sum(r.precision_at_k for r in results) / n, 4),
            mean_recall_at_k=round(sum(r.recall_at_k for r in results) / n, 4),
            mrr=round(sum(r.reciprocal_rank for r in results) / n, 4),
            mean_retrieval_relevance=round(
                sum(r.retrieval_relevance for r in results) / n, 4
            ),
            cases=results,
        )


def build_default_cases_from_store(vector_store: VectorStoreService) -> List[EvaluationCase]:
    """Generate sanity-check evaluation cases from currently indexed documents."""
    docs = vector_store.list_documents()
    if not docs:
        return []

    cases: List[EvaluationCase] = []
    for doc in docs[:5]:
        stem = Path(doc.document_name).stem.replace("_", " ").replace("-", " ")
        cases.append(
            EvaluationCase(
                question=f"What are the main topics covered in {stem}?",
                relevant_document_names=[doc.document_name],
            )
        )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocuMind AI RAG retrieval evaluation.")
    parser.add_argument("--cases", type=str, help="Path to JSON file with evaluation cases.")
    parser.add_argument("--top-k", type=int, default=5, help="K for Precision@K / Recall@K / MRR.")
    parser.add_argument("--no-rerank", action="store_true", help="Disable cross-encoder reranking.")
    args = parser.parse_args()

    settings = get_settings()
    embedding_service = EmbeddingService(settings.embedding_model)
    vector_store = VectorStoreService(settings.chroma_persist_dir, settings.registry_path)
    retriever = SemanticRetriever(embedding_service, vector_store, settings.retrieval_top_k)
    reranker = CrossEncoderReranker(settings.reranker_model, settings.rerank_top_k)
    evaluator = RAGEvaluator(retriever, reranker, candidate_k=settings.retrieval_top_k)

    if args.cases:
        raw = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        cases = [EvaluationCase.model_validate(item) for item in raw]
    else:
        cases = build_default_cases_from_store(vector_store)

    report = evaluator.evaluate(
        cases=cases,
        top_k=args.top_k,
        use_reranker=not args.no_rerank,
    )
    print(json.dumps(report.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
