"""Unit tests for hybrid dense + sparse retrieval and Reciprocal Rank Fusion (RRF)."""

from universal_rag.services.retrieval.hybrid import BM25Scorer, reciprocal_rank_fusion
from universal_rag.vectorstore.base import VectorSearchResult


def make_vs_result(
    pid: str,
    score: float,
    content: str,
    ds_id: str = "ds1",
    doc_id: str = "doc1",
) -> VectorSearchResult:
    return VectorSearchResult(
        id=pid,
        score=score,
        knowledge_base_id="kb1",
        dataset_id=ds_id,
        document_id=doc_id,
        chunk_index=0,
        content=content,
        version=1,
        metadata={"filename": "test.txt"},
    )


def test_bm25_scorer_prioritizes_exact_matches() -> None:
    scorer = BM25Scorer()
    docs = [
        "General introduction to software development principles.",
        "Error handling: HTTP status 503 SERVICE_UNAVAILABLE indicates service outage.",
        "Team meeting agenda for Thursday afternoon.",
    ]

    scores = scorer.score_documents("SERVICE_UNAVAILABLE 503", docs)
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]
    assert scores[0] == 0.0


def test_reciprocal_rank_fusion_combines_ranks_fairly() -> None:
    # Dense results: [p1, p2, p3]
    dense_results = [
        make_vs_result("p1", 0.95, "Doc 1 content"),
        make_vs_result("p2", 0.85, "Doc 2 content"),
        make_vs_result("p3", 0.75, "Doc 3 content"),
    ]
    # Sparse results: [p2, p3, p4] (p2 is top in sparse, p1 is missing)
    sparse_results = [
        make_vs_result("p2", 4.5, "Doc 2 content"),
        make_vs_result("p3", 2.1, "Doc 3 content"),
        make_vs_result("p4", 1.8, "Doc 4 content"),
    ]

    fused = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        k=60,
        limit=4,
    )

    # p2 was #2 in dense and #1 in sparse -> receives highest combined RRF score:
    # RRF(p2) = 1/(60+2) + 1/(60+1) = 0.0161 + 0.0163 = 0.0324
    # RRF(p1) = 1/(60+1) = 0.0163
    assert len(fused) == 4
    assert fused[0].id == "p2"
    assert fused[0].metadata["_dense_score"] == 0.85
    assert fused[0].metadata["_sparse_score"] == 4.5
