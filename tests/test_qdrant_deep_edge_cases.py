"""Comprehensive offline unit and edge-case test suite for QdrantVectorStore.

Closes coverage gaps without requiring live Qdrant Cloud access by testing the full
filter assembly, payload parsing, legacy shape fallback, error sanitization, and fallback
branches against AsyncQdrantClient specifications.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client.http import models as qmodels

from universal_rag.core.errors import ConflictError, VectorStoreError
from universal_rag.vectorstore.base import VectorPoint
from universal_rag.vectorstore.qdrant import QdrantVectorStore, sanitize_qdrant_error


@pytest.fixture
def mock_qdrant_client() -> AsyncMock:
    """Fixture providing a mocked AsyncQdrantClient."""
    return AsyncMock()


@pytest.fixture
def qdrant_store(mock_qdrant_client: AsyncMock) -> QdrantVectorStore:
    """Fixture providing a QdrantVectorStore instance with injected mock client."""
    return QdrantVectorStore(
        url="https://xyz-mock.qdrant.io:6333",
        api_key="super_secret_qdrant_api_key_12345",
        timeout=5.0,
        client=mock_qdrant_client,
    )


def test_sanitize_qdrant_error_masks_api_keys() -> None:
    """Verify regex masking on various API key formats."""
    raw = "Request failed on https://xyz.qdrant.io?api_key=th1s-1s-a-s3cr3t-t0k3n&other=1"
    sanitized = sanitize_qdrant_error(raw)
    assert "th1s-1s-a-s3cr3t-t0k3n" not in sanitized
    assert "api_key=********" in sanitized

    raw2 = "HTTP 401: api-key=abc123xyz rejected"
    assert "api-key=********" in sanitize_qdrant_error(raw2)


@pytest.mark.asyncio
async def test_lazy_client_init_and_close() -> None:
    """Verify lazy AsyncQdrantClient construction and clean shutdown."""
    store = QdrantVectorStore(url="https://mock.qdrant.io:6333", api_key="secret", timeout=3.0)
    assert store._client is None
    client = store.client
    assert client is not None
    assert store._client is client

    mock_internal_close = AsyncMock()
    client.close = mock_internal_close
    await store.close()
    mock_internal_close.assert_awaited_once()
    assert store._client is None

    # Closing again when already closed is safe
    await store.close()


@pytest.mark.asyncio
async def test_collection_exists_success_and_error(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test collection existence check and error wrapping."""
    mock_qdrant_client.collection_exists.return_value = True
    assert await qdrant_store.collection_exists("test_col") is True

    mock_qdrant_client.collection_exists.return_value = False
    assert await qdrant_store.collection_exists("test_col") is False

    mock_qdrant_client.collection_exists.side_effect = Exception(
        "Connection refused; api_key=secret_xyz"
    )
    with pytest.raises(VectorStoreError) as exc_info:
        await qdrant_store.collection_exists("test_col")
    assert "secret_xyz" not in str(exc_info.value.details)
    assert "api_key=********" in str(exc_info.value.details)


@pytest.mark.asyncio
async def test_get_collection_dimension_formats(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test vector dimension inspection across various Qdrant payload schemas."""
    # 1. Non-existent collection returns None
    mock_qdrant_client.collection_exists.return_value = False
    assert await qdrant_store.get_collection_dimension("missing_col") is None

    # 2. Exists with standard object vectors config
    mock_qdrant_client.collection_exists.return_value = True
    info_mock = MagicMock()
    info_mock.config.params.vectors = MagicMock(size=1024)
    mock_qdrant_client.get_collection.return_value = info_mock
    assert await qdrant_store.get_collection_dimension("col_1024") == 1024

    # 3. Exists with dict/named vectors config (empty string key)
    info_mock2 = MagicMock()
    info_mock2.config.params.vectors = {"": MagicMock(size=768)}
    mock_qdrant_client.get_collection.return_value = info_mock2
    assert await qdrant_store.get_collection_dimension("col_768") == 768

    # 4. Exists but unparseable params returns None
    info_mock3 = MagicMock()
    info_mock3.config.params.vectors = None
    mock_qdrant_client.get_collection.return_value = info_mock3
    assert await qdrant_store.get_collection_dimension("col_none") is None

    # 5. Exception wrapped safely
    mock_qdrant_client.get_collection.side_effect = RuntimeError("Socket timeout")
    with pytest.raises(VectorStoreError):
        await qdrant_store.get_collection_dimension("col_err")


@pytest.mark.asyncio
async def test_ensure_collection_creates_new(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test collection creation and payload index setup when collection does not exist."""
    mock_qdrant_client.collection_exists.return_value = False

    await qdrant_store.ensure_collection("test_col", dimension=1024, distance="Cosine")

    mock_qdrant_client.create_collection.assert_awaited_once()
    call_args = mock_qdrant_client.create_collection.call_args[1]
    assert call_args["collection_name"] == "test_col"
    assert call_args["vectors_config"].size == 1024
    assert call_args["vectors_config"].distance == qmodels.Distance.COSINE

    # Payload indexes created for document_id, dataset_id, version, content
    assert mock_qdrant_client.create_payload_index.await_count == 4


@pytest.mark.asyncio
async def test_ensure_collection_dimension_mismatch_raises_conflict(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test that existing collection with incompatible dimension raises ConflictError."""
    mock_qdrant_client.collection_exists.return_value = True
    info_mock = MagicMock()
    info_mock.config.params.vectors = MagicMock(size=768)
    mock_qdrant_client.get_collection.return_value = info_mock

    with pytest.raises(ConflictError) as exc_info:
        await qdrant_store.ensure_collection("test_col", dimension=1024)

    assert "Existing Qdrant collection 'test_col' has vector dimension 768" in str(exc_info.value)
    assert exc_info.value.details["existing_dimension"] == 768
    assert exc_info.value.details["required_dimension"] == 1024


@pytest.mark.asyncio
async def test_ensure_collection_tolerates_existing_indexes(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Verify that index creation exceptions (e.g. index already exists) are tolerated."""
    mock_qdrant_client.collection_exists.return_value = True
    info_mock = MagicMock()
    info_mock.config.params.vectors = MagicMock(size=1024)
    mock_qdrant_client.get_collection.return_value = info_mock
    # All create_payload_index calls raise
    mock_qdrant_client.create_payload_index.side_effect = RuntimeError("Index already exists")

    # Should succeed idempotently without error
    await qdrant_store.ensure_collection("test_col", dimension=1024)


@pytest.mark.asyncio
async def test_delete_collection_branches(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test delete_collection when missing, present, or on failure."""
    mock_qdrant_client.collection_exists.return_value = False
    assert await qdrant_store.delete_collection("missing_col") is False

    mock_qdrant_client.collection_exists.return_value = True
    mock_qdrant_client.delete_collection.return_value = True
    assert await qdrant_store.delete_collection("present_col") is True

    mock_qdrant_client.delete_collection.side_effect = Exception("Deletion failed: api_key=secret")
    with pytest.raises(VectorStoreError) as exc_info:
        await qdrant_store.delete_collection("err_col")
    assert "secret" not in str(exc_info.value.details)


@pytest.mark.asyncio
async def test_upsert_formatting_and_error(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test batch upsert payload conversion and error sanitization."""
    points = [
        VectorPoint(
            id="p-1",
            vector=[0.1, 0.2, 0.3],
            knowledge_base_id="kb-1",
            dataset_id="ds-1",
            document_id="doc-1",
            chunk_index=0,
            content="Hello world",
            version=1,
            metadata={"source": "test.txt"},
        )
    ]

    await qdrant_store.upsert("test_col", points)
    mock_qdrant_client.upsert.assert_awaited_once()
    call_args = mock_qdrant_client.upsert.call_args[1]
    assert call_args["collection_name"] == "test_col"
    q_points = call_args["points"]
    assert len(q_points) == 1
    assert q_points[0].id == "p-1"
    assert q_points[0].payload["content"] == "Hello world"
    assert q_points[0].payload["version"] == 1

    # Exception handling
    mock_qdrant_client.upsert.side_effect = Exception("Upsert error: api-key=abc")
    with pytest.raises(VectorStoreError):
        await qdrant_store.upsert("test_col", points)


@pytest.mark.asyncio
async def test_search_filter_assembly_and_legacy_fallbacks(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test search filter compilation and fallback to safe defaults on legacy payloads."""
    # Simulate points returned by Qdrant
    legacy_point = MagicMock()
    legacy_point.id = "point-leg"
    legacy_point.score = 0.88
    # Missing version, chunk_index, and metadata
    legacy_point.payload = {
        "knowledge_base_id": "kb-legacy",
        "dataset_id": "ds-legacy",
        "document_id": "doc-legacy",
        "content": "Legacy chunk content",
    }

    results_mock = MagicMock()
    results_mock.points = [legacy_point]
    mock_qdrant_client.query_points.return_value = results_mock

    results = await qdrant_store.search(
        collection_name="test_col",
        query_vector=[0.1, 0.2],
        limit=5,
        dataset_ids=["ds-1", "ds-2"],
        score_threshold=0.5,
        filter_criteria={"topic": "ai", "language": "en"},
    )

    assert len(results) == 1
    r = results[0]
    assert r.id == "point-leg"
    assert r.score == 0.88
    assert r.version == 1  # Safe fallback for legacy points without version
    assert r.chunk_index == 0  # Safe fallback
    assert r.metadata == {}  # Safe fallback

    # Verify query_points invocation filter
    call_kwargs = mock_qdrant_client.query_points.call_args[1]
    query_filter = call_kwargs["query_filter"]
    assert query_filter is not None
    # Must have 3 conditions: dataset MatchAny, metadata.topic MatchValue, metadata.language MatchValue
    assert len(query_filter.must) == 3


@pytest.mark.asyncio
async def test_sparse_search_primary_and_fallback_path(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test sparse search using MatchText and fallback to base scroll with BM25 ranking."""
    # 1. Primary path: MatchText returns results
    scored_point = MagicMock()
    scored_point.id = "p-sparse-1"
    scored_point.payload = {
        "content": "Machine learning and deep neural networks",
        "version": 2,
    }
    mock_qdrant_client.scroll.return_value = ([scored_point], None)

    res = await qdrant_store.sparse_search(
        collection_name="test_col",
        query_text="neural networks",
        limit=5,
        dataset_ids=["ds-1"],
    )
    assert len(res) == 1
    assert res[0].id == "p-sparse-1"
    assert res[0].score > 0.0

    # 2. Fallback path: MatchText raises exception, falls back to query_filter scroll
    mock_qdrant_client.scroll.side_effect = [
        RuntimeError("Text index not found"),  # Primary MatchText fails
        ([scored_point], None),  # Fallback succeeds
    ]
    res2 = await qdrant_store.sparse_search(
        collection_name="test_col",
        query_text="neural networks",
        limit=5,
    )
    assert len(res2) == 1
    assert res2[0].id == "p-sparse-1"

    # 3. Empty points returns empty list
    mock_qdrant_client.scroll.side_effect = None
    mock_qdrant_client.scroll.return_value = ([], None)
    res_empty = await qdrant_store.sparse_search(
        collection_name="test_col",
        query_text="anything",
    )
    assert res_empty == []


@pytest.mark.asyncio
async def test_delete_by_document_version_branches(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test delete_by_document_version for v1 (with IsEmpty fallback), specific version, and older_than."""
    # 1. Version 1: should include version==1 OR IsEmptyCondition(version)
    await qdrant_store.delete_by_document_version("test_col", "doc-1", version=1)
    call_kwargs1 = mock_qdrant_client.delete.call_args[1]
    filter1 = call_kwargs1["points_selector"]
    assert len(filter1.must) == 2  # document_id condition + version==1/empty filter

    # 2. Version 3: single MatchValue
    await qdrant_store.delete_by_document_version("test_col", "doc-1", version=3)
    call_kwargs2 = mock_qdrant_client.delete.call_args[1]
    filter2 = call_kwargs2["points_selector"]
    assert len(filter2.must) == 2

    # 3. Older than version 3: range lt=3 OR IsEmptyCondition
    await qdrant_store.delete_by_document_version("test_col", "doc-1", older_than_version=3)
    call_kwargs3 = mock_qdrant_client.delete.call_args[1]
    filter3 = call_kwargs3["points_selector"]
    assert len(filter3.must) == 2


@pytest.mark.asyncio
async def test_delete_by_document_id_and_dataset_id(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test deletion by document_id and dataset_id with error wrapping."""
    await qdrant_store.delete_by_document_id("test_col", "doc-xyz")
    mock_qdrant_client.delete.assert_awaited()

    await qdrant_store.delete_by_dataset_id("test_col", "ds-xyz")
    mock_qdrant_client.delete.assert_awaited()

    mock_qdrant_client.delete.side_effect = Exception("Delete failed: api_key=secret")
    with pytest.raises(VectorStoreError):
        await qdrant_store.delete_by_document_id("test_col", "doc-xyz")

    with pytest.raises(VectorStoreError):
        await qdrant_store.delete_by_dataset_id("test_col", "ds-xyz")


@pytest.mark.asyncio
async def test_health_check_states(
    qdrant_store: QdrantVectorStore, mock_qdrant_client: AsyncMock
) -> None:
    """Test health check success, timeout, and exception branches."""
    # 1. Success
    mock_qdrant_client.get_collections.return_value = MagicMock()
    is_healthy, latency, err = await qdrant_store.health_check(timeout=2.0)
    assert is_healthy is True
    assert latency >= 0.0
    assert err is None

    # 2. Timeout
    async def slow_collections() -> None:
        await asyncio.sleep(0.5)

    mock_qdrant_client.get_collections.side_effect = TimeoutError()
    is_healthy2, _, err2 = await qdrant_store.health_check(timeout=0.1)
    assert is_healthy2 is False
    assert "timed out after" in str(err2)

    # 3. Generic exception with secret masking
    mock_qdrant_client.get_collections.side_effect = Exception(
        "Cluster unavailable; api_key=super_secret"
    )
    is_healthy3, _, err3 = await qdrant_store.health_check(timeout=1.0)
    assert is_healthy3 is False
    assert "super_secret" not in str(err3)
    assert "api_key=********" in str(err3)
