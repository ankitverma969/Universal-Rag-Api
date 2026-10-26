"""Tests for local embedding provider interface and contracts."""

import pytest

from universal_rag.core.errors import EmbeddingError
from universal_rag.services.embeddings.local import LocalEmbeddingService


def test_local_embedding_service_defaults() -> None:
    """Verify local embedding service default attributes and dimensions."""
    service = LocalEmbeddingService()
    assert service.model_id == "Qwen/Qwen3-Embedding-0.6B"
    assert service.dimension == 1024
    assert not service.is_loaded
    assert "Instruct: Given a web search query" in service.query_prefix


def test_asymmetric_query_formatting() -> None:
    """Verify query prefix is prepended to search queries for asymmetric retrieval."""
    service = LocalEmbeddingService(
        query_prefix="Represent this sentence for searching relevant passages: "
    )
    raw_query = "What is the refund policy?"
    formatted = service.format_query(raw_query)
    assert formatted.startswith("Represent this sentence for searching relevant passages: ")
    assert "What is the refund policy?" in formatted

    # Idempotent: should not duplicate prefix if already present
    formatted_again = service.format_query(formatted)
    assert formatted_again.count("Represent this sentence") == 1


def test_document_formatting_omits_query_prefix() -> None:
    """Verify document chunks do not receive the query instruction prefix."""
    service = LocalEmbeddingService(
        query_prefix="Represent this sentence for searching relevant passages: "
    )
    doc_text = "Standard warranty is 12 months from purchase date."
    formatted = service.format_document(doc_text)
    assert not formatted.startswith("Represent this sentence")
    assert formatted == doc_text


def test_dimension_validation() -> None:
    """Verify dimension validation detects vector size mismatches."""
    service = LocalEmbeddingService(dimension=384)
    assert service.validate_dimension([0.1] * 384) is True
    assert service.validate_dimension([0.1] * 512) is False
    assert service.validate_dimension([0.1] * 128) is False


def test_lifecycle_load_and_unload() -> None:
    """Verify model loading and unloading state transitions."""
    service = LocalEmbeddingService()
    assert not service.is_loaded
    service.load_model()
    assert service.is_loaded
    service.unload_model()
    assert not service.is_loaded


@pytest.mark.asyncio
async def test_embed_empty_query_raises_error() -> None:
    """Verify empty query string triggers an EmbeddingError."""
    service = LocalEmbeddingService()
    with pytest.raises(EmbeddingError) as exc_info:
        await service.embed_query("   ")
    assert "empty search query" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_embed_empty_document_chunk_raises_error() -> None:
    """Verify empty document string triggers an EmbeddingError."""
    service = LocalEmbeddingService()
    with pytest.raises(EmbeddingError) as exc_info:
        await service.embed_documents(["Valid text", "   "])
    assert "empty document chunks" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_embed_empty_document_list_returns_empty() -> None:
    """Verify empty list of documents returns empty list without error."""
    service = LocalEmbeddingService()
    result = await service.embed_documents([])
    assert result == []
