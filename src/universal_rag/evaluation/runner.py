"""Benchmark runner executing and evaluating 5 retrieval configurations against benchmark dataset."""

import time
from dataclasses import dataclass

from universal_rag.evaluation.dataset import EVALUATION_CORPUS, EVALUATION_QUERIES
from universal_rag.evaluation.metrics import (
    compute_mrr,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)
from universal_rag.schemas.query import RetrievedChunk
from universal_rag.services.embeddings.local import LocalEmbeddingService
from universal_rag.services.reranking.cross_encoder import LocalCrossEncoderReranker
from universal_rag.services.retrieval.context_assembly import ContextAssembler, TokenEstimator
from universal_rag.services.retrieval.deduplication import deduplicate_chunks
from universal_rag.services.retrieval.hybrid import BM25Scorer, reciprocal_rank_fusion
from universal_rag.vectorstore.base import VectorSearchResult


@dataclass
class ConfigurationResult:
    config_name: str
    recall_at_3: float
    precision_at_3: float
    mrr: float
    ndcg_at_3: float
    avg_tokens: float
    avg_latency_ms: float
    is_mock: bool = True
    avg_retrieval_latency_ms: float = 0.0
    avg_rerank_latency_ms: float = 0.0
    queries_evaluated: int = 7
    queries_with_relevance: int = 6


async def run_retrieval_benchmark(use_mock: bool = True) -> list[ConfigurationResult]:
    """Execute the 5 RAG retrieval configurations against the benchmark corpus.

    Args:
        use_mock: If True, uses deterministic token-overlap and semantic proxy embeddings/reranker.
                  If False, loads live local model weights when present.
    """
    embedding_service = LocalEmbeddingService(dimension=1024, mock_mode=use_mock)
    reranker = LocalCrossEncoderReranker(mock_mode=use_mock)
    bm25_scorer = BM25Scorer()
    context_assembler = ContextAssembler(TokenEstimator())

    # Pre-embed corpus documents
    corpus_docs = [doc.content for doc in EVALUATION_CORPUS]
    corpus_vectors = await embedding_service.embed_documents(corpus_docs)

    configurations = [
        "1. Dense Retrieval Only",
        "2. Dense Retrieval + Reranking",
        "3. Hybrid Retrieval (Dense + BM25)",
        "4. Hybrid Retrieval + Reranking",
        "5. Context Optimization (Token Budget 150)",
    ]

    results: list[ConfigurationResult] = []

    for config in configurations:
        recalls: list[float] = []
        precisions: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        token_counts: list[int] = []
        latencies: list[float] = []
        retrieval_latencies: list[float] = []
        rerank_latencies: list[float] = []

        for q in EVALUATION_QUERIES:
            t0 = time.perf_counter()

            # 1. Dense retrieval branch
            q_vec = await embedding_service.embed_query(q.query_text)
            dense_scored: list[tuple[str, float, str, dict[str, str]]] = []
            for doc, d_vec in zip(EVALUATION_CORPUS, corpus_vectors, strict=True):
                # Cosine dot-product similarity (vectors normalized)
                sim = sum(a * b for a, b in zip(q_vec, d_vec, strict=True))
                dense_scored.append((doc.id, sim, doc.content, doc.metadata))
            dense_scored.sort(key=lambda x: x[1], reverse=True)

            dense_results = [
                VectorSearchResult(
                    id=item[0],
                    score=round(item[1], 4),
                    knowledge_base_id="bench_kb",
                    dataset_id="bench_ds",
                    document_id=item[0],
                    chunk_index=0,
                    content=item[2],
                    version=1,
                    metadata=item[3],
                )
                for item in dense_scored
            ]

            # 2. Sparse BM25 retrieval branch
            bm25_scores = bm25_scorer.score_documents(q.query_text, corpus_docs)
            sparse_scored = [
                (doc.id, s, doc.content, doc.metadata)
                for doc, s in zip(EVALUATION_CORPUS, bm25_scores, strict=True)
            ]
            sparse_scored.sort(key=lambda x: x[1], reverse=True)
            sparse_results = [
                VectorSearchResult(
                    id=item[0],
                    score=round(item[1], 4),
                    knowledge_base_id="bench_kb",
                    dataset_id="bench_ds",
                    document_id=item[0],
                    chunk_index=0,
                    content=item[2],
                    version=1,
                    metadata=item[3],
                )
                for item in sparse_scored
            ]

            t_retrieval_done = time.perf_counter()
            retrieval_ms = (t_retrieval_done - t0) * 1000.0
            retrieval_latencies.append(retrieval_ms)

            rerank_ms = 0.0

            # 3. Apply Configuration Strategy
            if config == "1. Dense Retrieval Only":
                candidate_pts = dense_results[:5]
                chunks = [
                    RetrievedChunk(
                        rank=idx,
                        id=p.id,
                        knowledge_base_id=p.knowledge_base_id,
                        dataset_id=p.dataset_id,
                        document_id=p.document_id,
                        chunk_index=p.chunk_index,
                        content=p.content,
                        score=p.score,
                        dense_score=p.score,
                        filename=p.metadata.get("filename", ""),
                        metadata=p.metadata,
                    )
                    for idx, p in enumerate(candidate_pts, start=1)
                ]

            elif config == "2. Dense Retrieval + Reranking":
                candidate_pts = dense_results[:5]
                initial_chunks = [
                    RetrievedChunk(
                        rank=idx,
                        id=p.id,
                        knowledge_base_id=p.knowledge_base_id,
                        dataset_id=p.dataset_id,
                        document_id=p.document_id,
                        chunk_index=p.chunk_index,
                        content=p.content,
                        score=p.score,
                        dense_score=p.score,
                        filename=p.metadata.get("filename", ""),
                        metadata=p.metadata,
                    )
                    for idx, p in enumerate(candidate_pts, start=1)
                ]
                t_rrk0 = time.perf_counter()
                chunks, _ = await reranker.rerank_with_status(q.query_text, initial_chunks, limit=3)
                rerank_ms = (time.perf_counter() - t_rrk0) * 1000.0

            elif config == "3. Hybrid Retrieval (Dense + BM25)":
                fused = reciprocal_rank_fusion(dense_results, sparse_results, k=60, limit=5)
                chunks = [
                    RetrievedChunk(
                        rank=idx,
                        id=p.id,
                        knowledge_base_id=p.knowledge_base_id,
                        dataset_id=p.dataset_id,
                        document_id=p.document_id,
                        chunk_index=p.chunk_index,
                        content=p.content,
                        score=p.score,
                        dense_score=p.metadata.get("_dense_score"),
                        sparse_score=p.metadata.get("_sparse_score"),
                        filename=p.metadata.get("filename", ""),
                        metadata=p.metadata,
                    )
                    for idx, p in enumerate(fused, start=1)
                ]

            elif config == "4. Hybrid Retrieval + Reranking":
                fused = reciprocal_rank_fusion(dense_results, sparse_results, k=60, limit=5)
                initial_chunks = [
                    RetrievedChunk(
                        rank=idx,
                        id=p.id,
                        knowledge_base_id=p.knowledge_base_id,
                        dataset_id=p.dataset_id,
                        document_id=p.document_id,
                        chunk_index=p.chunk_index,
                        content=p.content,
                        score=p.score,
                        dense_score=p.metadata.get("_dense_score"),
                        sparse_score=p.metadata.get("_sparse_score"),
                        filename=p.metadata.get("filename", ""),
                        metadata=p.metadata,
                    )
                    for idx, p in enumerate(fused, start=1)
                ]
                t_rrk0 = time.perf_counter()
                chunks, _ = await reranker.rerank_with_status(q.query_text, initial_chunks, limit=3)
                rerank_ms = (time.perf_counter() - t_rrk0) * 1000.0

            else:  # "5. Context Optimization (Token Budget 150)"
                fused = reciprocal_rank_fusion(dense_results, sparse_results, k=60, limit=5)
                initial_chunks = [
                    RetrievedChunk(
                        rank=idx,
                        id=p.id,
                        knowledge_base_id=p.knowledge_base_id,
                        dataset_id=p.dataset_id,
                        document_id=p.document_id,
                        chunk_index=p.chunk_index,
                        content=p.content,
                        score=p.score,
                        filename=p.metadata.get("filename", ""),
                        metadata=p.metadata,
                    )
                    for idx, p in enumerate(fused, start=1)
                ]
                deduped = deduplicate_chunks(initial_chunks)
                t_rrk0 = time.perf_counter()
                reranked, _ = await reranker.rerank_with_status(q.query_text, deduped, limit=3)
                rerank_ms = (time.perf_counter() - t_rrk0) * 1000.0
                _, total_tokens, _, budgeted = context_assembler.assemble(
                    reranked, max_context_tokens=150, max_tokens_per_chunk=80
                )
                chunks = budgeted

            rerank_latencies.append(rerank_ms)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(latency_ms)

            # Evaluate Metrics
            retrieved_ids = [c.document_id for c in chunks]
            k = 3
            recalls.append(compute_recall_at_k(retrieved_ids, q.expected_chunk_ids, k))
            precisions.append(compute_precision_at_k(retrieved_ids, q.expected_chunk_ids, k))
            mrrs.append(compute_mrr(retrieved_ids, q.expected_chunk_ids))
            ndcgs.append(compute_ndcg_at_k(retrieved_ids, q.expected_chunk_ids, k))

            # Count Tokens
            total_text = " ".join(c.content for c in chunks)
            tokens = context_assembler.estimator.count_tokens(total_text)
            token_counts.append(tokens)

        rel_queries_count = sum(1 for q in EVALUATION_QUERIES if q.expected_chunk_ids)
        n_rel = rel_queries_count if rel_queries_count > 0 else len(EVALUATION_QUERIES)
        n_total = len(EVALUATION_QUERIES)

        results.append(
            ConfigurationResult(
                config_name=config,
                recall_at_3=round(sum(recalls) / n_rel, 4),
                precision_at_3=round(sum(precisions) / n_rel, 4),
                mrr=round(sum(mrrs) / n_rel, 4),
                ndcg_at_3=round(sum(ndcgs) / n_rel, 4),
                avg_tokens=round(sum(token_counts) / n_total, 1),
                avg_latency_ms=round(sum(latencies) / n_total, 2),
                is_mock=use_mock,
                avg_retrieval_latency_ms=round(sum(retrieval_latencies) / n_total, 2),
                avg_rerank_latency_ms=round(sum(rerank_latencies) / n_total, 2),
                queries_evaluated=n_total,
                queries_with_relevance=rel_queries_count,
            )
        )

    return results
