"""Markdown document parser."""

from typing import BinaryIO

from universal_rag.core.errors import ParsingError
from universal_rag.services.parsing.base import BaseDocumentParser, ParsedDocument


class MarkdownParser(BaseDocumentParser):
    """Parser for Markdown (.md, .markdown) documents."""

    def supports(self, content_type: str, filename: str = "") -> bool:
        ext = filename.lower()
        return (
            content_type in ("text/markdown", "text/x-markdown")
            or ext.endswith(".md")
            or ext.endswith(".markdown")
        )

    def parse(self, stream: BinaryIO, filename: str) -> ParsedDocument:
        """Decode and normalize markdown text while preserving structural markers."""
        raw_bytes = stream.read()

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = raw_bytes.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ParsingError(
                    f"Markdown document '{filename}' must be valid UTF-8 encoded text.",
                    details={"filename": filename},
                ) from exc

        # Normalize line endings and strip null bytes
        normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
        clean_text = normalized.strip()

        if not clean_text:
            raise ParsingError(
                f"Markdown document '{filename}' is empty or contains only whitespace.",
                details={"filename": filename},
            )

        return ParsedDocument(
            text=clean_text,
            metadata={
                "parser": "MarkdownParser",
                "filename": filename,
                "character_count": len(clean_text),
            },
            page_count=None,
            page_texts=[(1, clean_text)],
        )
