"""Tests for text chunker and sentence/paragraph splitting logic."""

import pytest

from universal_rag.services.chunking.text_chunker import TextChunker


def test_chunker_basic_split_and_indices() -> None:
    """Verify text is chunked deterministically with stable indices and character counts."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    text = (
        "This is paragraph one with enough content to test chunking.\n\n"
        "This is paragraph two which should trigger the boundary logic."
    )

    chunks = chunker.split_text(text)
    assert len(chunks) >= 2
    for idx, c in enumerate(chunks):
        assert c.chunk_index == idx
        assert c.character_count == len(c.content)
        assert c.token_estimate >= 1
        assert len(c.content) <= 120  # bounded near target chunk size


def test_chunker_invalid_overlap_raises_error() -> None:
    """Verify overlap greater than or equal to chunk size raises ValueError."""
    with pytest.raises(ValueError) as exc_info:
        TextChunker(chunk_size=100, chunk_overlap=100)
    assert "must be strictly less than" in str(exc_info.value)


def test_chunker_preserves_hindi_and_multilingual_unicode() -> None:
    """Verify chunking preserves Devanagari Hindi text without corrupting code points."""
    chunker = TextChunker(chunk_size=80, chunk_overlap=15)
    hindi_text = (
        "भारत एक महान देश है। यहाँ कई भाषाएँ बोली जाती हैं। "
        "विविधता में एकता हमारी पहचान है। नई दिल्ली भारत की राजधानी है।"
    )

    chunks = chunker.split_text(hindi_text)
    assert len(chunks) >= 2
    # Ensure no broken surrogate pairs or garbled characters
    full_reconstructed = " ".join(c.content for c in chunks)
    assert "भारत" in full_reconstructed
    assert "पहचान" in full_reconstructed


def test_chunker_handles_single_paragraph_longer_than_chunk_size() -> None:
    """Verify long single paragraphs without double newlines are split on sentences."""
    chunker = TextChunker(chunk_size=120, chunk_overlap=20)
    long_single_paragraph = (
        "Sentence number one explains the problem. "
        "Sentence number two introduces the proposed solution. "
        "Sentence number three outlines the experimental methodology. "
        "Sentence number four details the conclusive results."
    )

    chunks = chunker.split_text(long_single_paragraph)
    assert len(chunks) >= 2
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1
    # First chunk should have first sentences
    assert "Sentence number one" in chunks[0].content


def test_chunker_page_aware_splitting() -> None:
    """Verify multi-page documents maintain correct page attribution across chunks."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=15)
    page_texts = [
        (1, "Page one text content describing first section."),
        (2, "Page two text content describing second section."),
    ]

    chunks = chunker.split_page_aware_document(page_texts)
    assert len(chunks) == 2
    assert chunks[0].chunk_index == 0
    assert chunks[0].metadata["page_number"] == 1
    assert "Page one" in chunks[0].content

    assert chunks[1].chunk_index == 1
    assert chunks[1].metadata["page_number"] == 2
    assert "Page two" in chunks[1].content


def test_chunker_empty_text_returns_empty_list() -> None:
    """Verify empty or whitespace-only text returns an empty list without error."""
    chunker = TextChunker(chunk_size=200, chunk_overlap=20)
    assert chunker.split_text("") == []
    assert chunker.split_text("   \n\n\t   ") == []
