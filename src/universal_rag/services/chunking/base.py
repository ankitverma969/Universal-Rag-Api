"""Chunking and text splitting interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocumentChunk:
    """A segment of text suitable for vector embedding and retrieval."""

    chunk_index: int
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    character_count: int = 0
    token_estimate: int = 0


class BaseChunker(ABC):
    """Abstract interface for text splitting strategies."""

    @abstractmethod
    def split_text(self, text: str, metadata: dict[str, Any] | None = None) -> list[DocumentChunk]:
        """Split text into chunks with context preservation and overlap."""
