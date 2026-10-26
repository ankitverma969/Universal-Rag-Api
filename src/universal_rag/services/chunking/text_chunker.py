"""Deterministic paragraph- and sentence-aware text chunking service."""

import re
from typing import Any

from universal_rag.services.chunking.base import BaseChunker, DocumentChunk


class TextChunker(BaseChunker):
    """Splits text into chunks using paragraph and sentence boundaries with overlap.

    Note: chunk_size and chunk_overlap represent character lengths.
    Token count is approximated as character_count // 4.
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str, metadata: dict[str, Any] | None = None) -> list[DocumentChunk]:
        """Split a single text block into chunks preserving natural linguistic boundaries."""
        clean_text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not clean_text:
            return []

        base_meta = dict(metadata or {})
        chunks: list[DocumentChunk] = []

        # If text fits in a single chunk, return immediately
        if len(clean_text) <= self.chunk_size:
            return [
                DocumentChunk(
                    chunk_index=0,
                    content=clean_text,
                    metadata=base_meta,
                    character_count=len(clean_text),
                    token_estimate=max(1, len(clean_text) // 4),
                )
            ]

        # Break into paragraphs
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean_text) if p.strip()]

        # Decompose long paragraphs into sentence/phrase units
        units: list[str] = []
        for p in paragraphs:
            if len(p) <= self.chunk_size:
                units.append(p)
            else:
                # Split paragraph by sentence terminators
                sentences = re.split(r"(?<=[.!?।\n])\s+", p)
                for s in sentences:
                    s = s.strip()
                    if not s:
                        continue
                    if len(s) <= self.chunk_size:
                        units.append(s)
                    else:
                        # Split very long sentences by words
                        words = s.split(" ")
                        cur_w_part: list[str] = []
                        cur_w_len = 0
                        for w in words:
                            if cur_w_len + len(w) + 1 <= self.chunk_size:
                                cur_w_part.append(w)
                                cur_w_len += len(w) + 1
                            else:
                                if cur_w_part:
                                    units.append(" ".join(cur_w_part))
                                if len(w) > self.chunk_size:
                                    # Very long word (e.g. 600 chars without spaces)
                                    for i in range(0, len(w), self.chunk_size - self.chunk_overlap):
                                        units.append(w[i : i + self.chunk_size])
                                    cur_w_part = []
                                    cur_w_len = 0
                                else:
                                    cur_w_part = [w]
                                    cur_w_len = len(w)
                        if cur_w_part:
                            units.append(" ".join(cur_w_part))

        # Assemble units into chunks using target chunk_size and chunk_overlap
        current_chunk_parts: list[str] = []
        current_length = 0
        chunk_idx = 0

        for unit in units:
            unit_len = len(unit)
            # Check if adding unit exceeds chunk_size
            separator_len = 2 if current_chunk_parts else 0
            if current_length + separator_len + unit_len <= self.chunk_size:
                current_chunk_parts.append(unit)
                current_length += separator_len + unit_len
            else:
                if current_chunk_parts:
                    chunk_str = "\n\n".join(current_chunk_parts).strip()
                    if chunk_str:
                        chunks.append(
                            DocumentChunk(
                                chunk_index=chunk_idx,
                                content=chunk_str,
                                metadata=base_meta,
                                character_count=len(chunk_str),
                                token_estimate=max(1, len(chunk_str) // 4),
                            )
                        )
                        chunk_idx += 1

                    # Compute overlap from the end of the previous chunk
                    overlap_parts: list[str] = []
                    overlap_accum = 0
                    for part in reversed(current_chunk_parts):
                        if overlap_accum + len(part) <= self.chunk_overlap:
                            overlap_parts.insert(0, part)
                            overlap_accum += len(part) + 2
                        else:
                            break

                    current_chunk_parts = overlap_parts
                    current_length = sum(len(p) for p in current_chunk_parts) + (
                        2 * (len(current_chunk_parts) - 1) if current_chunk_parts else 0
                    )

                # Add current unit
                current_chunk_parts.append(unit)
                current_length += (2 if len(current_chunk_parts) > 1 else 0) + unit_len

        # Final chunk
        if current_chunk_parts:
            chunk_str = "\n\n".join(current_chunk_parts).strip()
            if chunk_str and (not chunks or chunks[-1].content != chunk_str):
                chunks.append(
                    DocumentChunk(
                        chunk_index=chunk_idx,
                        content=chunk_str,
                        metadata=base_meta,
                        character_count=len(chunk_str),
                        token_estimate=max(1, len(chunk_str) // 4),
                    )
                )

        return chunks

    def split_page_aware_document(
        self,
        page_texts: list[tuple[int, str]],
        metadata: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """Chunk a multi-page document while preserving page attribution."""
        base_meta = dict(metadata or {})
        all_chunks: list[DocumentChunk] = []
        global_chunk_idx = 0

        for page_num, text in page_texts:
            page_meta = {**base_meta, "page_number": page_num}
            page_chunks = self.split_text(text, metadata=page_meta)
            for chunk in page_chunks:
                all_chunks.append(
                    DocumentChunk(
                        chunk_index=global_chunk_idx,
                        content=chunk.content,
                        metadata=chunk.metadata,
                        character_count=chunk.character_count,
                        token_estimate=chunk.token_estimate,
                    )
                )
                global_chunk_idx += 1

        return all_chunks
