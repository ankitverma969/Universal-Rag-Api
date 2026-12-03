"""Retrieval evaluation metrics, test datasets, and benchmark runner."""

from universal_rag.evaluation.metrics import (
    compute_mrr,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)
from universal_rag.evaluation.runner import run_retrieval_benchmark

__all__ = [
    "compute_recall_at_k",
    "compute_precision_at_k",
    "compute_mrr",
    "compute_ndcg_at_k",
    "run_retrieval_benchmark",
]
