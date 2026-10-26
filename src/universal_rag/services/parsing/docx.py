"""DOCX document parser using python-docx."""

import logging
from typing import BinaryIO

import docx

from universal_rag.core.errors import ParsingError
from universal_rag.services.parsing.base import BaseDocumentParser, ParsedDocument

logger = logging.getLogger(__name__)


class DOCXParser(BaseDocumentParser):
    """Parser for Microsoft Word (.docx) documents."""

    def supports(self, content_type: str, filename: str = "") -> bool:
        ext = filename.lower()
        return content_type in (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/msword",
        ) or ext.endswith(".docx")

    def parse(self, stream: BinaryIO, filename: str) -> ParsedDocument:
        """Extract plain text from paragraphs and tables of a DOCX stream."""
        try:
            doc = docx.Document(stream)
        except Exception as exc:
            raise ParsingError(
                f"Malformed or unreadable DOCX document '{filename}': {exc}",
                details={"filename": filename},
            ) from exc

        parts: list[str] = []

        # Extract text from paragraphs
        for p in doc.paragraphs:
            text = p.text.replace("\x00", "").strip()
            if text:
                parts.append(text)

        # Extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_texts = [cell.text.replace("\x00", "").strip() for cell in row.cells]
                row_line = " | ".join(t for t in row_texts if t)
                if row_line:
                    parts.append(row_line)

        full_text = "\n\n".join(parts).strip()

        if not full_text:
            raise ParsingError(
                f"DOCX document '{filename}' contains no extractable text.",
                details={"filename": filename},
            )

        return ParsedDocument(
            text=full_text,
            metadata={
                "parser": "DOCXParser",
                "filename": filename,
                "character_count": len(full_text),
            },
            page_count=None,
            page_texts=[(1, full_text)],
        )
