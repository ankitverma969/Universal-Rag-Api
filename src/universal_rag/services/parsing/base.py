"""Document parser interface and data representations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, BinaryIO


@dataclass
class ParsedDocument:
    """Standard representation of parsed document content and extracted metadata."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    page_count: int | None = None
    page_texts: list[tuple[int, str]] = field(default_factory=list)


class BaseDocumentParser(ABC):
    """Abstract interface for file parsers (PDF, DOCX, Markdown, Text)."""

    @abstractmethod
    def supports(self, content_type: str, filename: str = "") -> bool:
        """Check if parser can process the given MIME type and/or filename extension."""

    @abstractmethod
    def parse(self, stream: BinaryIO, filename: str) -> ParsedDocument:
        """Extract plain text and structured metadata from a file stream."""
