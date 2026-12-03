"""Standard IR evaluation metrics: Recall@K, Precision@K, MRR, and nDCG@K."""

import math


def compute_recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Calculate Recall@K: fraction of relevant items retrieved in top K."""
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / len(relevant_ids)


def compute_precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Calculate Precision@K: fraction of top K items that are relevant."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / k


def compute_mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Calculate Mean Reciprocal Rank (MRR): 1 / rank of first relevant item."""
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Calculate Normalized Discounted Cumulative Gain (nDCG@K) for binary relevance."""
    top_k = retrieved_ids[:k]
    dcg = 0.0
    for idx, item in enumerate(top_k, start=1):
        if item in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)

    # Ideal DCG: all relevant items ranked at the top
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))

    if idcg <= 0.0:
        return 0.0
    return dcg / idcg
