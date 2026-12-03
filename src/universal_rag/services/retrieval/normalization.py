"""Safe, lightweight query normalization preserving multilingual text, identifiers, and code."""

import re
import unicodedata


def normalize_query(query: str) -> tuple[str, str]:
    """Normalize user query while strictly preserving semantic meaning.

    Returns:
        tuple[str, str]: (original_query, normalized_query)
    """
    original = query
    # 1. Unicode NFKC normalization (composes standard characters without altering Hindi/Devanagari matras)
    normalized = unicodedata.normalize("NFKC", query)

    # 2. Normalize whitespace (collapses multiple spaces, tabs, and newlines to single space)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    # 3. Strip surrounding quotes if matched (e.g. "exact phrase" -> exact phrase for general search)
    # but do NOT strip internal punctuation or identifiers (e.g. 'user_id', 'v1.0')
    if (normalized.startswith('"') and normalized.endswith('"')) or (
        normalized.startswith("'") and normalized.endswith("'")
    ):
        if len(normalized) >= 2:
            inner = normalized[1:-1].strip()
            if inner:
                normalized = inner

    return original, normalized
