"""Regression test suite for Category F: Text Normalization, Chunking, and Invariants."""

import pytest

from universal_rag.services.chunking.text_chunker import TextChunker


def test_chunker_parameter_boundaries() -> None:
    """Verify chunker parameter boundary constraints and zero-overlap support."""
    # 1. Overlap >= size must raise ValueError
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=150)

    # 2. Overlap = 0 is valid and creates non-overlapping segments
    chunker = TextChunker(chunk_size=100, chunk_overlap=0)
    assert chunker.chunk_overlap == 0

    text = "Paragraph One.\n\nParagraph Two.\n\nParagraph Three."
    chunks = chunker.split_text(text)
    assert len(chunks) >= 1
    for c in chunks:
        assert len(c.content) <= 100


def test_chunker_empty_and_whitespace_inputs() -> None:
    """Verify empty and whitespace-only text yield empty chunk lists."""
    chunker = TextChunker(chunk_size=200, chunk_overlap=20)
    assert chunker.split_text("") == []
    assert chunker.split_text("   \n\t\r\n   ") == []


def test_chunker_exact_size_and_boundary_transitions() -> None:
    """Verify exact-size chunks and one-character boundary crossings."""
    chunker = TextChunker(chunk_size=50, chunk_overlap=10)

    # 1. Exactly 1 character
    single_char = chunker.split_text("A")
    assert len(single_char) == 1
    assert single_char[0].content == "A"
    assert single_char[0].character_count == 1
    assert single_char[0].token_estimate == 1

    # 2. Exactly at chunk_size boundary (50 chars)
    exact_text = "x" * 50
    exact_chunks = chunker.split_text(exact_text)
    assert len(exact_chunks) == 1
    assert len(exact_chunks[0].content) == 50

    # 3. One character beyond chunk_size (51 chars)
    plus_one = "x" * 51
    plus_one_chunks = chunker.split_text(plus_one)
    assert len(plus_one_chunks) > 1
    for chunk in plus_one_chunks:
        assert len(chunk.content) <= 50


def test_chunker_pathological_unbroken_tokens_no_hang() -> None:
    """Verify long unbroken strings (e.g. 5000 character hex/base64) chunk safely without hanging."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    long_unbroken = "a" * 2000

    chunks = chunker.split_text(long_unbroken)
    assert len(chunks) > 1
    # Verify no chunk exceeds chunk_size
    for c in chunks:
        assert len(c.content) <= 100
    # Verify monotonically increasing chunk indexes
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_chunker_multilingual_and_devanagari_sentence_boundaries() -> None:
    """Verify sentence splitting respects Devanagari danda (।) and multilingual punctuation."""
    chunker = TextChunker(chunk_size=120, chunk_overlap=20)
    hindi_text = (
        "पहला वाक्य यहाँ समाप्त होता है। "
        "दूसरा वाक्य बहुत महत्वपूर्ण जानकारी प्रदान करता है। "
        "तीसरा वाक्य निष्कर्ष प्रस्तुत करता है।"
    )
    chunks = chunker.split_text(hindi_text)
    assert len(chunks) >= 1
    combined = " ".join(c.content for c in chunks)
    assert "पहला वाक्य" in combined
    assert "तीसरा वाक्य" in combined


def test_chunker_page_aware_splitting_and_attribution() -> None:
    """Verify multi-page splitting maintains monotonic global chunk indices and page attribution."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=10)
    pages = [
        (1, "Page one text content is introductory."),
        (2, "Page two text details implementation architecture and database schemas."),
        (3, "Page three concludes with deployment guidelines."),
    ]
    meta = {"doc_id": "test-uuid-123"}
    chunks = chunker.split_page_aware_document(pages, metadata=meta)

    assert len(chunks) >= 3
    # Verify global monotonic indexing
    for idx, c in enumerate(chunks):
        assert c.chunk_index == idx
        assert c.metadata["doc_id"] == "test-uuid-123"
        assert "page_number" in c.metadata

    # Check page numbers
    page_numbers = [c.metadata["page_number"] for c in chunks]
    assert 1 in page_numbers
    assert 2 in page_numbers
    assert 3 in page_numbers
