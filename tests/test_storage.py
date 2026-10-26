"""Tests for durable document storage and local filesystem backend."""

import io
import uuid
from pathlib import Path

import pytest

from universal_rag.core.errors import NotFoundError, StorageError, ValidationError
from universal_rag.services.storage.local import LocalStorage


@pytest.fixture
def temp_storage(tmp_path: Path) -> LocalStorage:
    """Provide LocalStorage instance backed by temporary directory."""
    return LocalStorage(base_dir=tmp_path / "uploads")


@pytest.mark.asyncio
async def test_storage_save_and_retrieve_success(temp_storage: LocalStorage) -> None:
    """Verify storing a valid file computes sha256 and retrieves the stream."""
    dataset_id = uuid.uuid4()
    content = b"Sample document text for durable storage testing."
    stream = io.BytesIO(content)

    meta = await temp_storage.save_file(
        stream=stream,
        filename="test_doc.txt",
        dataset_id=dataset_id,
        max_size_bytes=1024 * 1024,
        content_type="text/plain",
    )

    assert meta.file_size_bytes == len(content)
    assert meta.storage_key.startswith(str(dataset_id))
    assert meta.storage_key.endswith(".txt")
    assert meta.sha256_checksum is not None

    # Retrieve and verify stream content
    read_stream = temp_storage.get_file_stream(meta.storage_key)
    with read_stream:
        retrieved_content = read_stream.read()
    assert retrieved_content == content


@pytest.mark.asyncio
async def test_storage_rejects_empty_file(temp_storage: LocalStorage) -> None:
    """Verify empty file (0 bytes) is rejected with ValidationError."""
    dataset_id = uuid.uuid4()
    stream = io.BytesIO(b"")

    with pytest.raises(ValidationError) as exc_info:
        await temp_storage.save_file(
            stream=stream,
            filename="empty.txt",
            dataset_id=dataset_id,
            max_size_bytes=1024,
            content_type="text/plain",
        )

    assert "empty (0 bytes)" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_storage_enforces_max_size_limit(temp_storage: LocalStorage) -> None:
    """Verify files exceeding max_size_bytes are aborted during streaming read."""
    dataset_id = uuid.uuid4()
    large_content = b"A" * 5000
    stream = io.BytesIO(large_content)

    with pytest.raises(ValidationError) as exc_info:
        await temp_storage.save_file(
            stream=stream,
            filename="oversized.txt",
            dataset_id=dataset_id,
            max_size_bytes=1000,  # 1000 bytes limit
            content_type="text/plain",
        )

    assert "exceeds maximum allowed upload size" in str(exc_info.value.message)


def test_storage_path_traversal_protection(temp_storage: LocalStorage) -> None:
    """Verify path traversal storage keys are rejected with StorageError."""
    with pytest.raises(StorageError) as exc_info:
        temp_storage.get_file_stream("../../../windows/system32/cmd.exe")
    assert "path traversal attempt detected" in str(exc_info.value.message)


def test_storage_missing_file_raises_404(temp_storage: LocalStorage) -> None:
    """Verify reading non-existent storage key raises NotFoundError."""
    with pytest.raises(NotFoundError):
        temp_storage.get_file_stream(f"{uuid.uuid4()}/non_existent.bin")


@pytest.mark.asyncio
async def test_storage_delete_file(temp_storage: LocalStorage) -> None:
    """Verify file deletion removes file from disk."""
    dataset_id = uuid.uuid4()
    stream = io.BytesIO(b"Temporary file content")
    meta = await temp_storage.save_file(
        stream=stream,
        filename="temp.txt",
        dataset_id=dataset_id,
        max_size_bytes=1024 * 1024,
        content_type="text/plain",
    )

    assert temp_storage.file_exists(meta.storage_key) is True
    deleted = await temp_storage.delete_file(meta.storage_key)
    assert deleted is True
    assert temp_storage.file_exists(meta.storage_key) is False
