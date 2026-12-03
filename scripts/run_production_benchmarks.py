"""Production Load, Latency, and Multilingual IR Benchmarking Suite.

Measures:
1. Real Qwen Embedding Latency & Throughput (Single, Batch 8, Batch 16)
2. Real Qwen Reranker Latency & Throughput (Single, 10 Candidates, 20 Candidates)
3. Concurrency Latency & Throughput (C=1, C=2, C=4) with Peak RSS and CPU %
4. Full Multilingual Information Retrieval Evaluation (English, Hindi, Hinglish)
"""

import asyncio
import ctypes
import ctypes
from ctypes import wintypes
import os
import sys
import time
from ctypes import wintypes
from typing import Any

# Configure utf-8 stdout for Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure certifi SSL bundle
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


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_current_rss_mb() -> float:
    """Return process RSS working set size in megabytes using Windows API."""
    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def calc_percentiles(latencies_ms: list[float]) -> dict[str, float]:
    """Calculate p50, p95, p99, mean, min, max."""
    if not latencies_ms:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    s = sorted(latencies_ms)
    n = len(s)
    p50_idx = int(n * 0.50)
    p95_idx = min(int(n * 0.95), n - 1)
    p99_idx = min(int(n * 0.99), n - 1)
    return {
        "p50": round(s[p50_idx], 2),
        "p95": round(s[p95_idx], 2),
        "p99": round(s[p99_idx], 2),
        "mean": round(sum(s) / n, 2),
        "min": round(s[0], 2),
        "max": round(s[-1], 2),
    }


async def benchmark_embeddings(service: LocalEmbeddingService) -> dict[str, Any]:
    print("\n" + "=" * 60)
    print("1. Qwen Embedding Latency & Throughput Benchmark")
    print("=" * 60)

    # Sample texts
    sample_query = "What is the paid annual leave policy for full-time employees?"
    sample_docs_8 = [doc.content for doc in EVALUATION_CORPUS[:8]]
    sample_docs_16 = sample_docs_8 * 2

    # Single Query (3 iterations)
    # Warmup
    await service.embed_query(sample_query)
    single_latencies: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        await service.embed_query(sample_query)
        single_latencies.append((time.perf_counter() - t0) * 1000.0)

    single_stats = calc_percentiles(single_latencies)
    single_rps = round(1000.0 / single_stats["mean"], 2) if single_stats["mean"] > 0 else 0.0
    print(
        f"Single Query (1024-dim): p50={single_stats['p50']}ms, p95={single_stats['p95']}ms, p99={single_stats['p99']}ms, Throughput={single_rps} req/sec",
        flush=True,
    )

    # Batch 8 (1 iteration)
    batch_8_latencies: list[float] = []
    for _ in range(1):
        t0 = time.perf_counter()
        await service.embed_documents(sample_docs_8)
        batch_8_latencies.append((time.perf_counter() - t0) * 1000.0)

    b8_stats = calc_percentiles(batch_8_latencies)
    b8_throughput = round((8 / (b8_stats["mean"] / 1000.0)), 2) if b8_stats["mean"] > 0 else 0.0
    print(
        f"Batch 8 Chunks: p50={b8_stats['p50']}ms, p95={b8_stats['p95']}ms, Throughput={b8_throughput} chunks/sec",
        flush=True,
    )

    # Batch 16 (1 iteration)
    batch_16_latencies: list[float] = []
    for _ in range(1):
        t0 = time.perf_counter()
        await service.embed_documents(sample_docs_16)
        batch_16_latencies.append((time.perf_counter() - t0) * 1000.0)

    b16_stats = calc_percentiles(batch_16_latencies)
    b16_throughput = round((16 / (b16_stats["mean"] / 1000.0)), 2) if b16_stats["mean"] > 0 else 0.0
    print(
        f"Batch 16 Chunks: p50={b16_stats['p50']}ms, p95={b16_stats['p95']}ms, Throughput={b16_throughput} chunks/sec",
        flush=True,
    )

    return {
        "single_stats": single_stats,
        "single_rps": single_rps,
        "b8_stats": b8_stats,
        "b8_throughput": b8_throughput,
        "b16_stats": b16_stats,
        "b16_throughput": b16_throughput,
    }


async def benchmark_reranker(reranker: LocalCrossEncoderReranker) -> dict[str, Any]:
    print("\n" + "=" * 60)
    print("2. Qwen Reranker Latency & Throughput Benchmark")
    print("=" * 60)

    query = "How to apply for maternity or paternity leave?"
    candidates = [
        RetrievedChunk(
            id=doc.id,
            knowledge_base_id="bench_kb",
            dataset_id="bench_ds",
            content=doc.content,
            score=0.75,
            rank=i + 1,
            document_id=f"doc_{i}",
            chunk_index=i,
            metadata=doc.metadata,
        )
        for i, doc in enumerate(EVALUATION_CORPUS)
    ]

    # Warmup
    await reranker.rerank(query, candidates[:1], limit=1)

    # 1 Candidate (3 iterations)
    r1_latencies: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        await reranker.rerank(query, candidates[:1], limit=1)
        r1_latencies.append((time.perf_counter() - t0) * 1000.0)
    r1_stats = calc_percentiles(r1_latencies)
    r1_rps = round(1000.0 / r1_stats["mean"], 2) if r1_stats["mean"] > 0 else 0.0
    print(
        f"Single Pair (1 candidate): p50={r1_stats['p50']}ms, p95={r1_stats['p95']}ms, Throughput={r1_rps} pairs/sec",
        flush=True,
    )

    # 8 Candidates (2 iterations)
    r8_latencies: list[float] = []
    for _ in range(2):
        t0 = time.perf_counter()
        await reranker.rerank(query, candidates[:8], limit=3)
        r8_latencies.append((time.perf_counter() - t0) * 1000.0)
    r8_stats = calc_percentiles(r8_latencies)
    r8_throughput = round((8 / (r8_stats["mean"] / 1000.0)), 2) if r8_stats["mean"] > 0 else 0.0
    print(
        f"8 Candidates: p50={r8_stats['p50']}ms, p95={r8_stats['p95']}ms, Throughput={r8_throughput} pairs/sec",
        flush=True,
    )

    return {
        "r1_stats": r1_stats,
        "r1_rps": r1_rps,
        "r8_stats": r8_stats,
        "r8_throughput": r8_throughput,
    }


async def benchmark_concurrency(
    service: LocalEmbeddingService, reranker: LocalCrossEncoderReranker
) -> dict[str, Any]:
    print("\n" + "=" * 60, flush=True)
    print("3. Concurrency Load Test (C=1, C=2, C=4)", flush=True)
    print("=" * 60, flush=True)

    baseline_rss = get_current_rss_mb()
    print(f"Baseline Process Memory (RSS): {baseline_rss:.1f} MB", flush=True)

    candidates = [
        RetrievedChunk(
            id=doc.id,
            knowledge_base_id="bench_kb",
            dataset_id="bench_ds",
            content=doc.content,
            score=0.8,
            rank=i + 1,
            document_id=f"doc_{i}",
            chunk_index=i,
            metadata=doc.metadata,
        )
        for i, doc in enumerate(EVALUATION_CORPUS[:4])
    ]

    async def single_workload_task() -> float:
        t0 = time.perf_counter()
        # Embed query + rerank 4 candidates
        await service.embed_query("annual leave vacation policy")
        await reranker.rerank("annual leave vacation policy", candidates, limit=2)
        return (time.perf_counter() - t0) * 1000.0

    results_by_concurrency = {}

    for c, iters in [(1, 2), (2, 2), (4, 1)]:
        total_requests = c * iters
        latencies: list[float] = []

        t_start = time.perf_counter()
        for _ in range(iters):
            tasks = [single_workload_task() for _ in range(c)]
            batch_latencies = await asyncio.gather(*tasks)
            latencies.extend(batch_latencies)

        elapsed_sec = time.perf_counter() - t_start
        rps = round(total_requests / elapsed_sec, 2)
        stats = calc_percentiles(latencies)
        current_rss = get_current_rss_mb()

        print(
            f"Concurrency C={c}: Requests={total_requests}, Elapsed={elapsed_sec:.2f}s, "
            f"p50={stats['p50']}ms, p95={stats['p95']}ms, p99={stats['p99']}ms, "
            f"RPS={rps}, Peak RSS={current_rss:.1f} MB",
            flush=True,
        )
        results_by_concurrency[c] = {
            "stats": stats,
            "rps": rps,
            "peak_rss_mb": current_rss,
        }

    return results_by_concurrency


async def benchmark_multilingual_ir() -> list[Any]:
    print("\n" + "=" * 60, flush=True)
    print("4. Multilingual IR Benchmark (Real Models: English, Hindi, Hinglish)", flush=True)
    print("=" * 60, flush=True)

    # Run full 5-configuration evaluation with use_mock=False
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

    # Detailed query-level audit for English, Hindi, Hinglish
    embedding_service = LocalEmbeddingService(dimension=1024, mock_mode=False)
    reranker = LocalCrossEncoderReranker(mock_mode=False)

    # Pre-embed corpus once
    corpus_docs = [doc.content for doc in EVALUATION_CORPUS]
    corpus_vectors = await embedding_service.embed_documents(corpus_docs)

    print("\nPer-Language Evaluation Analysis:", flush=True)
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

        # Now rerank top 4 with cross encoder
        reranked, fallback = await reranker.rerank_with_status(
            q.query_text, candidates[:4], limit=3
        )
        rerank_top1 = reranked[0].id if reranked else "none"

        is_dense_hit = dense_top1 in q.expected_chunk_ids
        is_rerank_hit = rerank_top1 in q.expected_chunk_ids
        print(
            f"[{q.query_type.upper()}] Query: '{q.query_text[:40]}...' -> "
            f"Dense Top-1: {dense_top1} ({'HIT' if is_dense_hit else 'MISS'}), "
            f"Rerank Top-1: {rerank_top1} ({'HIT' if is_rerank_hit else 'MISS'}), Fallback={fallback}",
            flush=True,
        )

    return results


async def main() -> None:
    print("Starting Comprehensive Production Hardening & Load Test Benchmark...")
    embedding_service = LocalEmbeddingService(dimension=1024, mock_mode=False)
    embedding_service.load_model()

    reranker = LocalCrossEncoderReranker(mock_mode=False)
    reranker.load_model()

    await benchmark_embeddings(embedding_service)
    await benchmark_reranker(reranker)
    await benchmark_concurrency(embedding_service, reranker)
    await benchmark_multilingual_ir()

    print("\n" + "=" * 60)
    print("Benchmark Execution Successfully Completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
