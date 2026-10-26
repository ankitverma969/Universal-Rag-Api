"""Document parser registry with deep format inspection and sanitization."""

import zipfile
from pathlib import Path
from typing import BinaryIO

from universal_rag.core.errors import ParsingError, ValidationError
from universal_rag.services.parsing.base import BaseDocumentParser, ParsedDocument
from universal_rag.services.parsing.docx import DOCXParser
from universal_rag.services.parsing.markdown import MarkdownParser
from universal_rag.services.parsing.pdf import PDFParser
from universal_rag.services.parsing.text import TextParser

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}


class DocumentParserRegistry:
    """Registry managing format inspection and parser dispatch."""

    def __init__(self) -> None:
        self.parsers: list[BaseDocumentParser] = [
            PDFParser(),
            DOCXParser(),
            MarkdownParser(),
            TextParser(),
        ]

    def validate_file_format(self, stream: BinaryIO, filename: str, content_type: str) -> str:
        """Inspect file extension and header magic bytes to detect spoofing.

        Returns detected canonical content type.
        Raises ValidationError if format is unsupported or spoofed.
        """
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            raise ValidationError(
                f"Unsupported file format '{ext}'. Allowed formats are: {allowed}",
                details={"filename": filename, "allowed_extensions": list(ALLOWED_EXTENSIONS)},
            )

        # Read first 512 bytes for signature verification
        initial_pos = stream.tell() if stream.seekable() else None
        header = stream.read(512)
        if stream.seekable() and initial_pos is not None:
            stream.seek(initial_pos)

        if not header:
            raise ValidationError(
                f"File '{filename}' is empty.",
                details={"filename": filename},
            )

        # 1. PDF Verification
        if ext == ".pdf":
            if not header.startswith(b"%PDF-"):
                raise ValidationError(
                    f"File '{filename}' has .pdf extension but lacks valid PDF magic bytes.",
                    details={"filename": filename},
                )
            return "application/pdf"

        # 2. DOCX Verification (PK zip archive containing word/ files)
        if ext == ".docx":
            if not header.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
                raise ValidationError(
                    f"File '{filename}' has .docx extension but is not a valid zip container.",
                    details={"filename": filename},
                )
            # Verify it contains Word components
            try:
                # Use in-memory buffer or current stream
                current_stream = stream
                if not stream.seekable():
                    # For non-seekable streams, we already read 512 bytes so this is just sanity
                    pass
                else:
                    with zipfile.ZipFile(current_stream, "r") as zf:
                        names = zf.namelist()
                        if not any(n.startswith("word/") for n in names):
                            raise ValidationError(
                                f"File '{filename}' is a zip archive but does not contain DOCX document structures.",
                                details={"filename": filename},
                            )
                    stream.seek(initial_pos)  # type: ignore[arg-type]
            except zipfile.BadZipFile as exc:
                raise ValidationError(
                    f"Corrupted or invalid DOCX archive '{filename}'.",
                    details={"filename": filename},
                ) from exc
            return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

        # 3. Plain Text and Markdown
        if ext in (".txt", ".md", ".markdown"):
            # Reject binary files spoofed as text (e.g. containing null bytes)
            if b"\x00" in header:
                raise ValidationError(
                    f"File '{filename}' has text extension but contains binary null bytes.",
                    details={"filename": filename},
                )
            return "text/markdown" if ext in (".md", ".markdown") else "text/plain"

        return content_type

    def parse(self, stream: BinaryIO, filename: str, content_type: str = "") -> ParsedDocument:
        """Validate header bytes and parse document text using the matched parser."""
        self.validate_file_format(stream, filename, content_type)

        for parser in self.parsers:
            if parser.supports(content_type, filename=filename):
                return parser.parse(stream, filename)

        raise ParsingError(
            f"No suitable parser registered for file '{filename}' ({content_type}).",
            details={"filename": filename, "content_type": content_type},
        )


DOCUMENT_PARSER_REGISTRY = DocumentParserRegistry()
