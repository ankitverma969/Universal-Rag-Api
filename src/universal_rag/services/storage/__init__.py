"""Document storage abstraction and implementations."""

from universal_rag.services.storage.base import BaseDocumentStorage, StorageMetadata
from universal_rag.services.storage.local import LocalStorage

__all__ = ["BaseDocumentStorage", "LocalStorage", "StorageMetadata"]
