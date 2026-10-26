"""Tests for document parsers (PDF, DOCX, TXT, Markdown) and registry."""

import io

import docx
import pypdf
import pytest

from universal_rag.core.errors import ParsingError, ValidationError
from universal_rag.services.parsing.docx import DOCXParser
from universal_rag.services.parsing.markdown import MarkdownParser
from universal_rag.services.parsing.pdf import PDFParser
from universal_rag.services.parsing.registry import DOCUMENT_PARSER_REGISTRY
from universal_rag.services.parsing.text import TextParser


def create_in_memory_pdf(pages: list[str]) -> io.BytesIO:
    """Helper creating a valid in-memory multi-page PDF using pypdf."""
    writer = pypdf.PdfWriter()
    for _ in pages:
        writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    buffer.seek(0)
    return buffer


def create_in_memory_docx(
    paragraphs: list[str], table_rows: list[list[str]] | None = None
) -> io.BytesIO:
    """Helper creating a valid in-memory DOCX using python-docx."""
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, cell_text in enumerate(row):
                table.cell(r_idx, c_idx).text = cell_text
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf


def test_text_parser_success() -> None:
    """Verify TextParser correctly extracts plain text and normalizes lines."""
    parser = TextParser()
    content = "First line.\r\nSecond line.\nThird line."
    stream = io.BytesIO(content.encode("utf-8"))

    parsed = parser.parse(stream, "notes.txt")
    assert "First line." in parsed.text
    assert "Second line." in parsed.text
    assert "\r" not in parsed.text
    assert parsed.metadata["parser"] == "TextParser"


def test_text_parser_hindi_multilingual() -> None:
    """Verify TextParser handles Hindi (Devanagari) and Hinglish without corrupting Unicode."""
    parser = TextParser()
    hindi_text = "यह एक उदाहरण दस्तावेज़ है। This is a bilingual test document."
    stream = io.BytesIO(hindi_text.encode("utf-8"))

    parsed = parser.parse(stream, "hindi_doc.txt")
    assert "यह एक उदाहरण दस्तावेज़ है।" in parsed.text
    assert "bilingual test document" in parsed.text


def test_text_parser_rejects_empty() -> None:
    """Verify TextParser raises ParsingError on empty text."""
    parser = TextParser()
    stream = io.BytesIO(b"   \n\t  ")

    with pytest.raises(ParsingError) as exc_info:
        parser.parse(stream, "empty.txt")
    assert "is empty or contains only whitespace" in str(exc_info.value.message)


def test_markdown_parser_success() -> None:
    """Verify MarkdownParser preserves headers and list structures."""
    parser = MarkdownParser()
    md_content = "# Title\n\n- Item 1\n- Item 2\n\n```python\nprint('hello')\n```"
    stream = io.BytesIO(md_content.encode("utf-8"))

    parsed = parser.parse(stream, "doc.md")
    assert "# Title" in parsed.text
    assert "- Item 1" in parsed.text
    assert "print('hello')" in parsed.text
    assert parsed.metadata["parser"] == "MarkdownParser"


def test_docx_parser_paragraphs_and_tables() -> None:
    """Verify DOCXParser extracts paragraphs and tabular data."""
    parser = DOCXParser()
    stream = create_in_memory_docx(
        paragraphs=["Introduction paragraph.", "Conclusion paragraph."],
        table_rows=[["Header A", "Header B"], ["Val 1", "Val 2"]],
    )

    parsed = parser.parse(stream, "report.docx")
    assert "Introduction paragraph." in parsed.text
    assert "Conclusion paragraph." in parsed.text
    assert "Header A | Header B" in parsed.text
    assert "Val 1 | Val 2" in parsed.text


def test_pdf_parser_rejects_empty_scanned_pdf() -> None:
    """Verify image-only / blank PDF without extractable text raises ParsingError."""
    parser = PDFParser()
    # Blank PDF has pages but 0 extractable text
    stream = create_in_memory_pdf(["", ""])

    with pytest.raises(ParsingError) as exc_info:
        parser.parse(stream, "scanned.pdf")
    assert "contains no extractable text" in str(exc_info.value.message)
    assert "OCR" in str(exc_info.value.message)


def test_parser_registry_rejects_spoofed_pdf() -> None:
    """Verify a non-PDF file renamed to .pdf is detected by magic bytes check."""
    stream = io.BytesIO(b"MZ\x90\x00FakeWindowsExecutableContent")

    with pytest.raises(ValidationError) as exc_info:
        DOCUMENT_PARSER_REGISTRY.parse(stream, "malicious.pdf", "application/pdf")
    assert "lacks valid PDF magic bytes" in str(exc_info.value.message)


def test_parser_registry_rejects_binary_spoofed_as_txt() -> None:
    """Verify binary null bytes in a .txt file are rejected."""
    stream = io.BytesIO(b"Normal prefix\x00\x01\x02BinaryTrash")

    with pytest.raises(ValidationError) as exc_info:
        DOCUMENT_PARSER_REGISTRY.parse(stream, "fake.txt", "text/plain")
    assert "contains binary null bytes" in str(exc_info.value.message)


def test_parser_registry_rejects_unsupported_extension() -> None:
    """Verify unsupported file extensions are rejected."""
    stream = io.BytesIO(b"data")

    with pytest.raises(ValidationError) as exc_info:
        DOCUMENT_PARSER_REGISTRY.parse(stream, "archive.rar", "application/x-rar")
    assert "Unsupported file format '.rar'" in str(exc_info.value.message)
