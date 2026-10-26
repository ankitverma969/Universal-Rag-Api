"""Base document storage interface and metadata definitions."""

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import BinaryIO


@dataclass(frozen=True)
class StorageMetadata:
    """Metadata recorded when a document file is durably stored."""

    storage_key: str
    file_size_bytes: int
    sha256_checksum: str
    content_type: str


class BaseDocumentStorage(ABC):
    """Abstract interface for storing and retrieving raw document files."""

    @abstractmethod
    async def save_file(
        self,
        stream: BinaryIO,
        filename: str,
        dataset_id: uuid.UUID,
        max_size_bytes: int,
        content_type: str,
    ) -> StorageMetadata:
        """Stream and save file content durably while enforcing upload limits.

        Raises:
            ValidationError: If file exceeds max_size_bytes or is empty.
            StorageError: If the underlying storage medium fails.
        """

    @abstractmethod
    def get_file_stream(self, storage_key: str) -> BinaryIO:
        """Retrieve a readable binary stream for the given storage key.

        Raises:
            NotFoundError: If the storage key does not exist.
            StorageError: If reading the file fails.
        """

    @abstractmethod
    async def delete_file(self, storage_key: str) -> bool:
        """Delete a stored file by its key. Returns True if deleted, False if not found."""

    @abstractmethod
    def file_exists(self, storage_key: str) -> bool:
        """Check if a file exists in storage."""
