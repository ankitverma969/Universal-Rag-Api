"""Plain text document parser."""

from typing import BinaryIO

from universal_rag.core.errors import ParsingError
from universal_rag.services.parsing.base import BaseDocumentParser, ParsedDocument


class TextParser(BaseDocumentParser):
    """Parser for plain text (.txt) documents."""

    def supports(self, content_type: str, filename: str = "") -> bool:
        ext = filename.lower()
        return content_type.startswith("text/plain") or ext.endswith(".txt")

    def parse(self, stream: BinaryIO, filename: str) -> ParsedDocument:
        """Decode and normalize plain text from binary stream."""
        raw_bytes = stream.read()

        text: str
        for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                text = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ParsingError(
                f"Failed to decode text document '{filename}'. Unsupported character encoding.",
                details={"filename": filename},
            )

        # Normalize line endings and strip null bytes
        normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
        clean_text = normalized.strip()

        if not clean_text:
            raise ParsingError(
                f"Text document '{filename}' is empty or contains only whitespace.",
                details={"filename": filename},
            )

        return ParsedDocument(
            text=clean_text,
            metadata={
                "parser": "TextParser",
                "filename": filename,
                "character_count": len(clean_text),
            },
            page_count=None,
            page_texts=[(1, clean_text)],
        )
