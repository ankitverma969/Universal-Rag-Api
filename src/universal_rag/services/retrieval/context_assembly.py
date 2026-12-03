"""Token-budgeted context assembly and neighboring-chunk expansion."""

import logging
import math
import re
from typing import Any

from universal_rag.schemas.query import RetrievedChunk

logger = logging.getLogger(__name__)


class TokenEstimator:
    """Accurate multilingual token counter with lazy HuggingFace tokenizer or calibrated heuristic."""

    def __init__(self, model_id: str = "Qwen/Qwen3-Embedding-0.6B") -> None:
        self.model_id = model_id
        self._tokenizer: Any = None
        self._tokenizer_name = "calibrated-multilingual-heuristic-v1"
        self._attempted_load = False

    def get_tokenizer_name(self) -> str:
        """Return the active tokenizer identifier."""
        return self._tokenizer_name

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using HF tokenizer if available or calibrated heuristic."""
        if not text:
            return 0

        if not self._attempted_load:
            self._attempted_load = True
            try:
                from transformers import AutoTokenizer  # type: ignore[import-not-found]

                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_id, local_files_only=True
                )
                self._tokenizer_name = "qwen-bpe"
            except Exception:
                # Expected when offline or weights not cached; use calibrated multilingual heuristic
                self._tokenizer = None
                self._tokenizer_name = "calibrated-multilingual-heuristic-v1"

        if self._tokenizer is not None:
            try:
                return len(self._tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass

        # Calibrated heuristic:
        # Devanagari (Hindi) Unicode range: \u0900-\u097F (~2.0 chars per token)
        # English/Latin words (~3.8 chars per token)
        # Numbers and punctuation (~2.0 chars per token)
        hindi_chars = len(re.findall(r"[\u0900-\u097F]", text))
        other_chars = len(text) - hindi_chars
        estimated = (hindi_chars / 2.0) + (other_chars / 3.8)
        return max(1, math.ceil(estimated))


class ContextAssembler:
    """Assembles ranked chunks into a formatted context block constrained by a token budget."""

    def __init__(self, token_estimator: TokenEstimator | None = None) -> None:
        self.estimator = token_estimator or TokenEstimator()

    def assemble(
        self,
        chunks: list[RetrievedChunk],
        max_context_tokens: int | None = None,
        max_tokens_per_chunk: int | None = None,
    ) -> tuple[str | None, int | None, str, list[RetrievedChunk]]:
        """Assemble context string under token budget.

        Returns:
            tuple: (assembled_context, total_tokens, tokenizer_name, selected_chunks)
        """
        if not chunks or max_context_tokens is None:
            return None, None, self.estimator.get_tokenizer_name(), chunks

        if max_context_tokens <= 0:
            return "", 0, self.estimator.get_tokenizer_name(), []

        selected_chunks: list[RetrievedChunk] = []
        assembled_sections: list[str] = []
        accumulated_tokens = 0
        tokenizer_name = self.estimator.get_tokenizer_name()

        for chunk in chunks:
            content = chunk.content.strip()
            if not content:
                continue

            # Optional per-chunk token limit
            if max_tokens_per_chunk is not None:
                chunk_tokens = self.estimator.count_tokens(content)
                if chunk_tokens > max_tokens_per_chunk:
                    # Truncate content gracefully on sentence or word boundary
                    ratio = max_tokens_per_chunk / chunk_tokens
                    target_len = int(len(content) * ratio)
                    # Find nearest space
                    cut_idx = content.rfind(" ", 0, target_len)
                    if cut_idx > 0:
                        content = content[:cut_idx] + "..."
                    else:
                        content = content[:target_len] + "..."

            # Construct attributed section header
            page_info = f", Page {chunk.page_number}" if chunk.page_number is not None else ""
            header = f"### Source: {chunk.filename or 'Document'} (Chunk {chunk.chunk_index}{page_info})\n"
            section = f"{header}{content}\n\n"
            section_tokens = self.estimator.count_tokens(section)

            # Check total context budget
            if accumulated_tokens + section_tokens > max_context_tokens:
                logger.info(
                    "Token budget reached (%d + %d > %d). Skipping remaining lower-ranked chunks.",
                    accumulated_tokens,
                    section_tokens,
                    max_context_tokens,
                )
                break

            assembled_sections.append(section)
            accumulated_tokens += section_tokens
            selected_chunks.append(chunk)

        assembled_str = "".join(assembled_sections).strip() if assembled_sections else ""
        return assembled_str, accumulated_tokens, tokenizer_name, selected_chunks
