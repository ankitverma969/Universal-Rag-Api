"""Unit tests for local cross-encoder reranker."""

import pytest

from universal_rag.core.errors import EmbeddingError
from universal_rag.schemas.query import RetrievedChunk
from universal_rag.services.reranking.cross_encoder import LocalCrossEncoderReranker


def make_chunk(cid: str, content: str, score: float = 0.5, doc_id: str = "doc1") -> RetrievedChunk:
    return RetrievedChunk(
        rank=1,
        id=cid,
        knowledge_base_id="kb_test",
        dataset_id="ds_test",
        document_id=doc_id,
        chunk_index=0,
        content=content,
        score=score,
        dense_score=score,
        filename="test.pdf",
    )


@pytest.mark.asyncio
async def test_reranker_reorders_by_relevance_and_preserves_dense_score() -> None:
    reranker = LocalCrossEncoderReranker(mock_mode=True)
    chunks = [
        make_chunk("c1", "The company cafeteria serves lunch from 12pm to 2pm.", score=0.85),
        make_chunk(
            "c2", "Full-time employees receive 20 days paid annual leave per year.", score=0.70
        ),
    ]

    reranked, fallback_used = await reranker.rerank_with_status(
        query="annual paid leave policy",
        chunks=chunks,
        limit=2,
    )

    assert fallback_used is False
    assert len(reranked) == 2
    # c2 is more semantically relevant to paid leave than lunch
    assert reranked[0].id == "c2"
    assert reranked[0].rank == 1
    assert reranked[0].rerank_score is not None
    assert reranked[0].dense_score == 0.70


@pytest.mark.asyncio
async def test_reranker_truncates_candidate_pool_exceeding_max() -> None:
    reranker = LocalCrossEncoderReranker(max_candidates=3, mock_mode=True)
    chunks = [make_chunk(f"c{i}", f"content passage {i}", score=0.5) for i in range(10)]

    reranked, fallback_used = await reranker.rerank_with_status("query", chunks, limit=2)
    assert fallback_used is False
    assert len(reranked) == 2


@pytest.mark.asyncio
async def test_reranker_fallback_on_error_when_configured() -> None:
    reranker = LocalCrossEncoderReranker(fallback_to_retrieval=True, mock_mode=False)
    # Simulate inference failure by monkeypatching _compute_scores
    reranker._is_loaded = True
    reranker._compute_scores = lambda *_args, **_kwargs: (_ for _ in ()).throw(  # type: ignore[method-assign]
        RuntimeError("CUDA out of memory")
    )

    chunks = [
        make_chunk("c1", "First chunk", score=0.9),
        make_chunk("c2", "Second chunk", score=0.8),
    ]

    fallback_chunks, fallback_used = await reranker.rerank_with_status("query", chunks, limit=2)
    assert fallback_used is True
    assert len(fallback_chunks) == 2
    assert fallback_chunks[0].id == "c1"
    assert fallback_chunks[0].rank == 1


@pytest.mark.asyncio
async def test_reranker_raises_when_fallback_disabled() -> None:
    reranker = LocalCrossEncoderReranker(fallback_to_retrieval=False, mock_mode=False)
    reranker._is_loaded = True
    reranker._compute_scores = lambda *_args, **_kwargs: (_ for _ in ()).throw(  # type: ignore[method-assign]
        RuntimeError("Model failure")
    )

    chunks = [make_chunk("c1", "First chunk", score=0.9)]
    with pytest.raises(RuntimeError, match="Model failure"):
        await reranker.rerank_with_status("query", chunks, limit=1)


@pytest.mark.asyncio
async def test_reranker_offline_mode_raises_when_weights_missing() -> None:
    reranker = LocalCrossEncoderReranker(
        model_id="nonexistent/fake-reranker",
        offline=True,
        mock_mode=False,
        fallback_to_retrieval=False,
    )
    chunks = [make_chunk("c1", "Some content", score=0.9)]
    with pytest.raises(EmbeddingError, match="not available in offline cache"):
        await reranker.rerank_with_status("query", chunks, limit=1)
