"""Regression test suite for Categories I, J, L, M: Retrieval Fusion, Diversity (MMR), and Context Assembly."""

from universal_rag.schemas.query import RetrievedChunk
from universal_rag.services.retrieval.context_assembly import ContextAssembler, TokenEstimator
from universal_rag.services.retrieval.deduplication import (
    apply_diversity_selection,
    compute_token_jaccard,
    deduplicate_chunks,
)
from universal_rag.services.retrieval.hybrid import reciprocal_rank_fusion
from universal_rag.vectorstore.base import VectorSearchResult


def make_vs_result(
    pid: str,
    score: float,
    content: str,
    doc_id: str = "doc-1",
    chunk_index: int = 0,
) -> VectorSearchResult:
    return VectorSearchResult(
        id=pid,
        score=score,
        knowledge_base_id="kb-1",
        dataset_id="ds-1",
        document_id=doc_id,
        chunk_index=chunk_index,
        content=content,
        version=1,
        metadata={"filename": "doc.txt"},
    )


def make_retrieved_chunk(
    cid: str,
    score: float,
    content: str,
    doc_id: str = "doc-1",
    chunk_index: int = 0,
    page_number: int | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid,
        score=score,
        content=content,
        knowledge_base_id="kb-1",
        document_id=doc_id,
        dataset_id="ds-1",
        chunk_index=chunk_index,
        version=1,
        filename="doc.txt",
        page_number=page_number,
    )


# ---------------------------------------------------------------------------
# 1. Reciprocal Rank Fusion (RRF) Edge Cases
# ---------------------------------------------------------------------------


def test_rrf_empty_dense_with_non_empty_sparse() -> None:
    """Verify RRF gracefully handles empty dense results and non-empty sparse results."""
    sparse = [make_vs_result("p1", 2.5, "Text 1"), make_vs_result("p2", 1.8, "Text 2")]
    fused = reciprocal_rank_fusion(dense_results=[], sparse_results=sparse, k=60, limit=5)
    assert len(fused) == 2
    assert fused[0].id == "p1"
    assert fused[0].metadata["_sparse_score"] == 2.5
    assert fused[0].metadata["_dense_score"] is None


def test_rrf_non_empty_dense_with_empty_sparse() -> None:
    """Verify RRF gracefully handles non-empty dense results and empty sparse results."""
    dense = [make_vs_result("p1", 0.9, "Text 1"), make_vs_result("p2", 0.8, "Text 2")]
    fused = reciprocal_rank_fusion(dense_results=dense, sparse_results=[], k=60, limit=5)
    assert len(fused) == 2
    assert fused[0].id == "p1"
    assert fused[0].metadata["_dense_score"] == 0.9
    assert fused[0].metadata["_sparse_score"] is None


def test_rrf_both_branches_empty() -> None:
    """Verify RRF returns empty list when both branches produce zero candidates."""
    fused = reciprocal_rank_fusion(dense_results=[], sparse_results=[], k=60, limit=10)
    assert fused == []


def test_rrf_tied_and_oversampled_limits() -> None:
    """Verify RRF limits output strictly to requested limit when pool is larger."""
    dense = [make_vs_result(f"p{i}", 1.0 - i * 0.1, f"Content {i}") for i in range(10)]
    fused = reciprocal_rank_fusion(dense_results=dense, sparse_results=[], k=60, limit=3)
    assert len(fused) == 3


# ---------------------------------------------------------------------------
# 2. Deduplication and Overlap Pruning
# ---------------------------------------------------------------------------


def test_deduplicate_chunks_exact_and_near_duplicates() -> None:
    """Verify exact duplicates and high Jaccard duplicates within same document are pruned."""
    chunks = [
        make_retrieved_chunk(
            "c1",
            0.95,
            "Antigravity RAG platform provides ingestion and retrieval APIs.",
            doc_id="doc-1",
        ),
        # Exact duplicate
        make_retrieved_chunk(
            "c2",
            0.90,
            "Antigravity RAG platform provides ingestion and retrieval APIs.",
            doc_id="doc-1",
        ),
        # Near duplicate (> 0.85 Jaccard) in same document (should be pruned)
        make_retrieved_chunk(
            "c3",
            0.85,
            "Antigravity RAG platform provides ingestion and retrieval APIs!",
            doc_id="doc-1",
        ),
        # Near duplicate (> 0.85 Jaccard) but in a DIFFERENT document (must NOT be pruned)
        make_retrieved_chunk(
            "c4",
            0.80,
            "Antigravity RAG platform provides ingestion and fast retrieval APIs.",
            doc_id="doc-2",
        ),
    ]

    deduped = deduplicate_chunks(chunks, overlap_threshold=0.85)
    # c1 kept, c2 dropped (exact dup), c3 dropped (near dup of c1 in doc-1), c4 kept (different doc)
    assert len(deduped) == 2
    assert deduped[0].id == "c1"
    assert deduped[1].id == "c4"


def test_compute_token_jaccard_boundaries() -> None:
    """Verify Jaccard computation on identical, disjoint, and empty strings."""
    assert compute_token_jaccard("", "") == 0.0
    assert compute_token_jaccard("apple banana", "orange grape") == 0.0
    assert compute_token_jaccard("hello world", "Hello World!") == 1.0


# ---------------------------------------------------------------------------
# 3. Maximal Marginal Relevance (MMR) Diversity Selection
# ---------------------------------------------------------------------------


def test_apply_diversity_selection_mmr_penalizes_redundancy() -> None:
    """Verify MMR mode selects diverse content over redundant high-scoring passages."""
    candidates = [
        make_retrieved_chunk("c1", 0.95, "Vector database indexing using Qdrant collections."),
        # Very similar to c1
        make_retrieved_chunk(
            "c2", 0.94, "Vector database indexing using Qdrant collection points."
        ),
        # Completely different topic with slightly lower relevance score
        make_retrieved_chunk("c3", 0.90, "PostgreSQL Alembic migration schema upgrade procedures."),
    ]

    # Passthrough mode (none) just takes top 2 by score
    none_res = apply_diversity_selection(candidates, limit=2, mode="none")
    assert [c.id for c in none_res] == ["c1", "c2"]

    # MMR mode with balanced lambda (0.5) should pick c1 first, then c3 (penalizing c2 for similarity to c1)
    mmr_res = apply_diversity_selection(candidates, limit=2, mode="mmr", mmr_lambda=0.5)
    assert [c.id for c in mmr_res] == ["c1", "c3"]


def test_apply_diversity_selection_boundary_cases() -> None:
    """Verify MMR handles empty pools, pool smaller than limit, and extreme lambda values."""
    # 1. Empty candidates
    assert apply_diversity_selection([], limit=5, mode="mmr") == []

    # 2. Pool smaller than limit returns full pool
    single = [make_retrieved_chunk("c1", 0.9, "Single chunk")]
    assert len(apply_diversity_selection(single, limit=5, mode="mmr")) == 1

    # 3. Pure relevance lambda=1.0 returns top by score
    cand = [
        make_retrieved_chunk("c1", 0.95, "Text A"),
        make_retrieved_chunk("c2", 0.90, "Text A variant"),
    ]
    pure_rel = apply_diversity_selection(cand, limit=2, mode="mmr", mmr_lambda=1.0)
    assert [c.id for c in pure_rel] == ["c1", "c2"]


# ---------------------------------------------------------------------------
# 4. Context Assembly and Token Budget Enforcement
# ---------------------------------------------------------------------------


def test_context_assembler_zero_and_negative_budgets() -> None:
    """Verify ContextAssembler respects zero and negative max_context_tokens."""
    assembler = ContextAssembler()
    chunks = [make_retrieved_chunk("c1", 0.9, "Sample content for context.")]

    # Budget = 0
    ctx_0, tokens_0, _, selected_0 = assembler.assemble(chunks, max_context_tokens=0)
    assert ctx_0 == ""
    assert tokens_0 == 0
    assert selected_0 == []

    # Negative budget
    ctx_neg, tokens_neg, _, selected_neg = assembler.assemble(chunks, max_context_tokens=-50)
    assert ctx_neg == ""
    assert tokens_neg == 0
    assert selected_neg == []


def test_context_assembler_strict_budget_adherence() -> None:
    """Verify ContextAssembler never exceeds the configured token budget."""
    estimator = TokenEstimator()
    assembler = ContextAssembler(token_estimator=estimator)

    long_text = (
        "This is a detailed paragraph explaining RAG pipelines with Qdrant and PostgreSQL. " * 5
    )
    chunks = [
        make_retrieved_chunk(f"c{i}", 0.9 - i * 0.1, long_text, chunk_index=i, page_number=i + 1)
        for i in range(5)
    ]

    # Set budget to allow exactly ~1 chunk under both BPE tokenizer (~95 tokens) and fallback heuristic (~125 tokens)
    budget = 150
    ctx, tokens, name, selected = assembler.assemble(chunks, max_context_tokens=budget)

    assert ctx is not None
    assert tokens is not None
    assert tokens <= budget
    assert len(selected) == 1
    assert len(selected) < len(chunks)
    # Check page attribution format in assembled context
    assert "### Source:" in ctx
    assert "(Chunk 0, Page 1)" in ctx


def test_context_assembler_per_chunk_token_truncation() -> None:
    """Verify per-chunk token limit truncates oversized chunks cleanly."""
    assembler = ContextAssembler()
    very_long_content = "Word " * 200
    chunk = make_retrieved_chunk("c1", 0.9, very_long_content)

    ctx, tokens, _, selected = assembler.assemble(
        [chunk],
        max_context_tokens=1000,
        max_tokens_per_chunk=20,  # enforce small per-chunk limit
    )
    assert ctx is not None
    assert "..." in ctx
    assert len(selected) == 1
