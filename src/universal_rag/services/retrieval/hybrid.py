"""BM25 sparse lexical scoring and Reciprocal Rank Fusion (RRF) for hybrid retrieval."""

import math
import re
from collections import Counter

from universal_rag.vectorstore.base import VectorSearchResult


def tokenize_lexical(text: str) -> list[str]:
    """Extract lowercase lexical tokens including multilingual/Devanagari words and alphanumeric identifiers."""
    # Matches alphanumeric words, underscores, and unicode word characters (including Hindi)
    return [w for w in re.findall(r"[\w]+", text.lower()) if len(w) > 0]


class BM25Scorer:
    """In-memory BM25 lexical ranker for candidate document passages."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def score_documents(
        self,
        query: str,
        documents: list[str],
    ) -> list[float]:
        """Compute BM25 scores for a list of documents given a query."""
        if not documents:
            return []

        q_tokens = tokenize_lexical(query)
        if not q_tokens:
            return [0.0] * len(documents)

        # Pre-tokenize all documents
        doc_tokens_list = [tokenize_lexical(doc) for doc in documents]
        n_docs = len(documents)
        total_len = sum(len(dt) for dt in doc_tokens_list)
        avgdl = total_len / n_docs if n_docs > 0 else 1.0

        # Document frequencies for query terms
        df: Counter[str] = Counter()
        for dt in doc_tokens_list:
            unique_terms = set(dt)
            for t in q_tokens:
                if t in unique_terms:
                    df[t] += 1

        # Calculate IDF for each query term
        idf: dict[str, float] = {}
        for t in q_tokens:
            count = df[t]
            # Standard Robertson-Spärck Jones IDF with smoothing
            idf[t] = math.log((n_docs - count + 0.5) / (count + 0.5) + 1.0)

        # Score each document
        scores: list[float] = []
        for dt in doc_tokens_list:
            doc_len = len(dt)
            if doc_len == 0:
                scores.append(0.0)
                continue

            tf = Counter(dt)
            doc_score = 0.0
            for t in q_tokens:
                term_freq = tf[t]
                if term_freq > 0:
                    numerator = term_freq * (self.k1 + 1.0)
                    denominator = term_freq + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                    doc_score += idf[t] * (numerator / denominator)

            scores.append(round(doc_score, 4))

        return scores


def reciprocal_rank_fusion(
    dense_results: list[VectorSearchResult],
    sparse_results: list[VectorSearchResult],
    k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    limit: int = 10,
) -> list[VectorSearchResult]:
    """Combine dense and sparse ranked lists via Reciprocal Rank Fusion (RRF).

    Formula:
        RRF_score(d) = (dense_weight / (k + rank_dense(d))) + (sparse_weight / (k + rank_sparse(d)))
    """
    scores: dict[str, float] = {}
    dense_scores: dict[str, float] = {}
    sparse_scores: dict[str, float] = {}
    points_by_id: dict[str, VectorSearchResult] = {}

    # Index dense ranks
    for rank, item in enumerate(dense_results, start=1):
        points_by_id[item.id] = item
        dense_scores[item.id] = item.score
        scores[item.id] = scores.get(item.id, 0.0) + (dense_weight / (k + rank))

    # Index sparse ranks
    for rank, item in enumerate(sparse_results, start=1):
        if item.id not in points_by_id:
            points_by_id[item.id] = item
        sparse_scores[item.id] = item.score
        scores[item.id] = scores.get(item.id, 0.0) + (sparse_weight / (k + rank))

    # Sort descending by fused RRF score
    sorted_ids = sorted(scores.keys(), key=lambda pid: scores[pid], reverse=True)

    fused_results: list[VectorSearchResult] = []
    for pid in sorted_ids[:limit]:
        item = points_by_id[pid]
        fused_score = round(scores[pid], 6)
        dense_s = dense_scores.get(pid)
        sparse_s = sparse_scores.get(pid)

        # Clone item with fused score and metadata
        cloned = VectorSearchResult(
            id=item.id,
            score=fused_score,
            knowledge_base_id=item.knowledge_base_id,
            dataset_id=item.dataset_id,
            document_id=item.document_id,
            chunk_index=item.chunk_index,
            content=item.content,
            version=item.version,
            metadata=dict(item.metadata),
        )
        # Store individual branch scores on metadata for schema mapping
        cloned.metadata["_dense_score"] = dense_s
        cloned.metadata["_sparse_score"] = sparse_s
        fused_results.append(cloned)

    return fused_results
