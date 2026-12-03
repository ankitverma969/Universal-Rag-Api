"""Multilingual IR Evaluation Benchmark for Universal RAG API.

Runs 5 retrieval configurations against the 8-document benchmark corpus across
English, Hindi, Hinglish, Technical, and Negative queries.
Calculates Recall@3, Precision@3, MRR, and nDCG@3.
"""

import asyncio
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import certifi

    os.environ["SSL_CERT_FILE"] = certifi.where()
except ImportError:
    pass

from universal_rag.evaluation.dataset import EVALUATION_CORPUS, EVALUATION_QUERIES
from universal_rag.evaluation.runner import run_retrieval_benchmark
from universal_rag.schemas.query import RetrievedChunk
from universal_rag.services.embeddings.local import LocalEmbeddingService
from universal_rag.services.reranking.cross_encoder import LocalCrossEncoderReranker


async def main() -> None:
    print("=" * 70, flush=True)
    print("Executing Multilingual Information Retrieval Evaluation (Real Qwen Models)", flush=True)
    print("=" * 70, flush=True)

    # 1. Run 5 configurations benchmark with real Qwen weights
    results = await run_retrieval_benchmark(use_mock=False)

    print("\nBenchmark Configuration Results:", flush=True)
    print(
        f"{'Configuration':<42} | {'Recall@3':<8} | {'Prec@3':<8} | {'MRR':<6} | {'nDCG@3':<8} | {'Avg Latency':<12}",
        flush=True,
    )
    print("-" * 95, flush=True)
    for res in results:
        print(
            f"{res.config_name:<42} | "
            f"{res.recall_at_3:<8.4f} | "
            f"{res.precision_at_3:<8.4f} | "
            f"{res.mrr:<6.4f} | "
            f"{res.ndcg_at_3:<8.4f} | "
            f"{res.avg_latency_ms:<10.2f} ms",
            flush=True,
        )

    # 2. Detailed Per-Language Relevance Audit
    print("\nPer-Language Relevance & Reranking Audit:", flush=True)
    embedding_service = LocalEmbeddingService(dimension=1024, mock_mode=False)
    embedding_service.load_model()
    reranker = LocalCrossEncoderReranker(mock_mode=False)
    reranker.load_model()

    corpus_docs = [doc.content for doc in EVALUATION_CORPUS]
    corpus_vectors = await embedding_service.embed_documents(corpus_docs)

    for q in EVALUATION_QUERIES:
        if not q.expected_chunk_ids:
            continue
        q_vec = await embedding_service.embed_query(q.query_text)
        candidates = []
        for doc, d_vec in zip(EVALUATION_CORPUS, corpus_vectors, strict=True):
            score = sum(a * b for a, b in zip(q_vec, d_vec, strict=True))
            candidates.append(
                RetrievedChunk(
                    id=doc.id,
                    knowledge_base_id="bench_kb",
                    dataset_id="bench_ds",
                    content=doc.content,
                    score=round(score, 4),
                    rank=1,
                    document_id="doc",
                    chunk_index=0,
                    metadata=doc.metadata,
                )
            )
        candidates.sort(key=lambda c: c.score, reverse=True)
        dense_top1 = candidates[0].id

        reranked, fallback = await reranker.rerank_with_status(
            q.query_text, candidates[:4], limit=3
        )
        rerank_top1 = reranked[0].id if reranked else "none"

        is_dense_hit = dense_top1 in q.expected_chunk_ids
        is_rerank_hit = rerank_top1 in q.expected_chunk_ids
        print(
            f"[{q.query_type.upper():<10}] '{q.query_text[:38]}...' -> "
            f"Dense Top-1: {dense_top1} ({'HIT' if is_dense_hit else 'MISS'}), "
            f"Rerank Top-1: {rerank_top1} ({'HIT' if is_rerank_hit else 'MISS'}), Fallback={fallback}",
            flush=True,
        )

    print("\n" + "=" * 70, flush=True)
    print("Multilingual IR Evaluation Completed Successfully!", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
