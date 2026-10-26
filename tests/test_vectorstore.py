"""Tests for vector store abstractions and QdrantCloud adapter."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from universal_rag.core.errors import VectorStoreError
from universal_rag.vectorstore.base import VectorPoint
from universal_rag.vectorstore.qdrant import QdrantVectorStore, sanitize_qdrant_error


def test_vector_point_payload_serialization() -> None:
    """Verify VectorPoint.to_payload correctly packages all metadata fields."""
    point = VectorPoint(
        id="chunk-uuid-1",
        vector=[0.1, 0.2, 0.3],
        knowledge_base_id="kb-100",
        dataset_id="ds-200",
        document_id="doc-300",
        chunk_index=4,
        content="This is chunk text.",
        metadata={"author": "Engineering", "page": 2},
    )
    payload = point.to_payload()
    assert payload["knowledge_base_id"] == "kb-100"
    assert payload["dataset_id"] == "ds-200"
    assert payload["document_id"] == "doc-300"
    assert payload["chunk_index"] == 4
    assert payload["content"] == "This is chunk text."
    assert payload["metadata"]["author"] == "Engineering"


def test_sanitize_qdrant_error() -> None:
    """Verify error sanitization strips API keys from log/exception strings."""
    raw_error = "Request to https://cloud.qdrant.io?api-key=secret-token-xyz failed."
    sanitized = sanitize_qdrant_error(raw_error)
    assert "secret-token-xyz" not in sanitized
    assert "api-key=********" in sanitized


@pytest.mark.asyncio
async def test_qdrant_ensure_collection_creates_when_missing() -> None:
    """Verify ensure_collection creates collection if not already existing."""
    mock_client = AsyncMock()
    mock_client.collection_exists.return_value = False

    store = QdrantVectorStore(
        url="http://mock-qdrant:6333",
        api_key="mock-key",
        client=mock_client,
    )
    await store.ensure_collection("kb_collection_1", dimension=384)

    mock_client.collection_exists.assert_awaited_once_with("kb_collection_1")
    mock_client.create_collection.assert_awaited_once()


@pytest.mark.asyncio
async def test_qdrant_upsert_invokes_client() -> None:
    """Verify upsert maps VectorPoints into PointStructs and invokes client.upsert."""
    mock_client = AsyncMock()
    store = QdrantVectorStore(
        url="http://mock-qdrant:6333",
        client=mock_client,
    )

    point = VectorPoint(
        id="pt-1",
        vector=[0.5] * 384,
        knowledge_base_id="kb-1",
        dataset_id="ds-1",
        document_id="doc-1",
        chunk_index=0,
        content="Hello world",
    )
    await store.upsert("kb_col", [point])

    mock_client.upsert.assert_awaited_once()
    call_kwargs = mock_client.upsert.call_args.kwargs
    assert call_kwargs["collection_name"] == "kb_col"
    assert len(call_kwargs["points"]) == 1
    assert call_kwargs["points"][0].id == "pt-1"


@pytest.mark.asyncio
async def test_qdrant_search_formats_results() -> None:
    """Verify search maps Qdrant query_points results into VectorSearchResult instances."""
    mock_client = AsyncMock()

    mock_point = MagicMock()
    mock_point.id = "result-pt-1"
    mock_point.score = 0.89
    mock_point.payload = {
        "knowledge_base_id": "kb-1",
        "dataset_id": "ds-1",
        "document_id": "doc-1",
        "chunk_index": 2,
        "content": "Retrieved content text",
        "metadata": {"source": "manual.pdf"},
    }

    mock_query_response = MagicMock()
    mock_query_response.points = [mock_point]
    mock_client.query_points.return_value = mock_query_response

    store = QdrantVectorStore(
        url="http://mock-qdrant:6333",
        client=mock_client,
    )

    results = await store.search(
        collection_name="kb_col",
        query_vector=[0.1] * 384,
        limit=5,
        dataset_ids=["ds-1"],
        score_threshold=0.7,
    )

    assert len(results) == 1
    assert results[0].id == "result-pt-1"
    assert results[0].score == 0.89
    assert results[0].content == "Retrieved content text"
    assert results[0].dataset_id == "ds-1"


@pytest.mark.asyncio
async def test_qdrant_health_check_returns_healthy() -> None:
    """Verify health_check returns True and latency when Qdrant responds."""
    mock_client = AsyncMock()
    mock_client.get_collections.return_value = MagicMock()

    store = QdrantVectorStore(
        url="http://mock-qdrant:6333",
        client=mock_client,
    )
    is_healthy, latency, err = await store.health_check()
    assert is_healthy is True
    assert latency >= 0.0
    assert err is None


@pytest.mark.asyncio
async def test_qdrant_health_check_returns_unhealthy_on_exception() -> None:
    """Verify health_check returns False and sanitized error when Qdrant fails."""
    mock_client = AsyncMock()
    mock_client.get_collections.side_effect = RuntimeError("Connection timeout api-key=secret123")

    store = QdrantVectorStore(
        url="http://mock-qdrant:6333",
        client=mock_client,
    )
    is_healthy, latency, err = await store.health_check()
    assert is_healthy is False
    assert err is not None
    assert "secret123" not in err
    assert "api-key=********" in err


@pytest.mark.asyncio
async def test_qdrant_delete_by_dataset_id() -> None:
    """Verify delete_by_dataset_id sends appropriate payload filter."""
    mock_client = AsyncMock()
    store = QdrantVectorStore(url="http://mock-qdrant:6333", client=mock_client)

    await store.delete_by_dataset_id("kb_col", "ds-999")
    mock_client.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_qdrant_delete_collection_handles_failure() -> None:
    """Verify delete_collection raises VectorStoreError on failure."""
    mock_client = AsyncMock()
    mock_client.delete_collection.side_effect = RuntimeError("Drop failed")

    store = QdrantVectorStore(url="http://mock-qdrant:6333", client=mock_client)
    with pytest.raises(VectorStoreError):
        await store.delete_collection("kb_col")
