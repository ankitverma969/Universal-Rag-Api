"""Unit tests for the IR evaluation metrics and benchmark suite."""

import pytest

from universal_rag.evaluation.metrics import (
    compute_mrr,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)
from universal_rag.evaluation.runner import run_retrieval_benchmark


def test_metric_calculations_exactness() -> None:
    # 2 target relevant items: {"doc_a", "doc_b"}
    relevant = {"doc_a", "doc_b"}
    # Retrieved ranking: ["doc_x", "doc_a", "doc_y", "doc_b"]
    retrieved = ["doc_x", "doc_a", "doc_y", "doc_b"]

    # At K=2: top 2 are ["doc_x", "doc_a"] -> 1 hit
    assert compute_recall_at_k(retrieved, relevant, k=2) == 0.5
    assert compute_precision_at_k(retrieved, relevant, k=2) == 0.5

    # At K=4: all 2 relevant items retrieved
    assert compute_recall_at_k(retrieved, relevant, k=4) == 1.0
    assert compute_precision_at_k(retrieved, relevant, k=4) == 0.5

    # First relevant item is at rank 2 -> MRR = 1/2 = 0.5
    assert compute_mrr(retrieved, relevant) == 0.5

    # nDCG at K=3:
    # DCG = 1 / log2(2 + 1) = 1 / 1.58496 = 0.6309
    # IDCG (ideal top 2 relevant in top 3): 1/log2(2) + 1/log2(3) = 1.0 + 0.6309 = 1.6309
    # nDCG = 0.6309 / 1.6309 = 0.3868
    ndcg = compute_ndcg_at_k(retrieved, relevant, k=3)
    assert 0.38 <= ndcg <= 0.39


def test_metric_boundary_and_zero_cases() -> None:
    """Verify evaluation metrics handle empty sets, disjoint lists, and non-positive K safely."""
    # 1. Empty relevant set
    assert compute_recall_at_k(["doc_1"], set(), k=5) == 0.0
    assert compute_precision_at_k(["doc_1"], set(), k=5) == 0.0
    assert compute_mrr(["doc_1"], set()) == 0.0
    assert compute_ndcg_at_k(["doc_1"], set(), k=5) == 0.0

    # 2. Empty retrieved list
    assert compute_recall_at_k([], {"doc_1"}, k=5) == 0.0
    assert compute_precision_at_k([], {"doc_1"}, k=5) == 0.0
    assert compute_mrr([], {"doc_1"}) == 0.0
    assert compute_ndcg_at_k([], {"doc_1"}, k=5) == 0.0

    # 3. Disjoint list (no relevant items retrieved)
    assert compute_recall_at_k(["doc_x", "doc_y"], {"doc_a"}, k=5) == 0.0
    assert compute_precision_at_k(["doc_x", "doc_y"], {"doc_a"}, k=5) == 0.0
    assert compute_mrr(["doc_x", "doc_y"], {"doc_a"}) == 0.0
    assert compute_ndcg_at_k(["doc_x", "doc_y"], {"doc_a"}, k=5) == 0.0

    # 4. Non-positive K (k=0, k=-1)
    assert compute_recall_at_k(["doc_a"], {"doc_a"}, k=0) == 0.0
    assert compute_precision_at_k(["doc_a"], {"doc_a"}, k=0) == 0.0
    assert compute_ndcg_at_k(["doc_a"], {"doc_a"}, k=0) == 0.0

    # 5. Perfect retrieval at top rank
    assert compute_recall_at_k(["doc_a"], {"doc_a"}, k=1) == 1.0
    assert compute_precision_at_k(["doc_a"], {"doc_a"}, k=1) == 1.0
    assert compute_mrr(["doc_a"], {"doc_a"}) == 1.0
    assert compute_ndcg_at_k(["doc_a"], {"doc_a"}, k=1) == 1.0


@pytest.mark.asyncio
async def test_run_retrieval_benchmark_executes_all_configurations() -> None:
    results = await run_retrieval_benchmark()
    assert len(results) == 5

    configs = [r.config_name for r in results]
    assert "1. Dense Retrieval Only" in configs
    assert "2. Dense Retrieval + Reranking" in configs
    assert "3. Hybrid Retrieval (Dense + BM25)" in configs
    assert "4. Hybrid Retrieval + Reranking" in configs
    assert "5. Context Optimization (Token Budget 150)" in configs

    for r in results:
        assert 0.0 <= r.recall_at_3 <= 1.0
        assert 0.0 <= r.precision_at_3 <= 1.0
        assert 0.0 <= r.mrr <= 1.0
        assert 0.0 <= r.ndcg_at_3 <= 1.0
        assert r.avg_tokens > 0
        assert r.avg_latency_ms >= 0.0
