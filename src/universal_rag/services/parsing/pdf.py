"""PDF Document parser using pypdf."""

import logging
from typing import BinaryIO

import pypdf

from universal_rag.core.errors import ParsingError
from universal_rag.services.parsing.base import BaseDocumentParser, ParsedDocument

logger = logging.getLogger(__name__)


class PDFParser(BaseDocumentParser):
    """Parser for Portable Document Format (.pdf) files."""

    def supports(self, content_type: str, filename: str = "") -> bool:
        ext = filename.lower()
        return content_type in ("application/pdf", "application/x-pdf") or ext.endswith(".pdf")

    def parse(self, stream: BinaryIO, filename: str) -> ParsedDocument:
        """Extract plain text and page metadata from a PDF stream."""
        try:
            reader = pypdf.PdfReader(stream)
        except Exception as exc:
            raise ParsingError(
                f"Malformed or unreadable PDF document '{filename}': {exc}",
                details={"filename": filename},
            ) from exc

        if reader.is_encrypted:
            raise ParsingError(
                f"PDF '{filename}' is encrypted or password-protected. Password-protected documents are not supported.",
                details={"filename": filename, "is_encrypted": True},
            )

        page_texts: list[tuple[int, str]] = []
        combined_text_parts: list[str] = []

        total_pages = len(reader.pages)
        for idx, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception as page_err:
                logger.warning(
                    "Failed extracting text from page %d of %s: %s", idx, filename, page_err
                )
                page_text = ""

            # Remove null bytes and clean up excessive whitespace
            clean_page_text = page_text.replace("\x00", "").strip()
            if clean_page_text:
                page_texts.append((idx, clean_page_text))
                combined_text_parts.append(clean_page_text)

        full_text = "\n\n".join(combined_text_parts).strip()

        if not full_text:
            raise ParsingError(
                f"PDF document '{filename}' contains no extractable text. Scanned image-only PDFs requiring OCR are not supported in this phase.",
                details={"filename": filename, "page_count": total_pages},
            )

        return ParsedDocument(
            text=full_text,
            metadata={
                "parser": "PDFParser",
                "filename": filename,
                "character_count": len(full_text),
            },
            page_count=total_pages,
            page_texts=page_texts,
        )
