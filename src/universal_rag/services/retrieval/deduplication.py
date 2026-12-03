"""Context deduplication, near-duplicate removal, and diversity selection (MMR)."""

import hashlib
import logging
import re
from typing import Literal

from universal_rag.schemas.query import RetrievedChunk

logger = logging.getLogger(__name__)


def compute_content_hash(text: str) -> str:
    """Generate SHA-256 hash of normalized text."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_token_jaccard(text_a: str, text_b: str) -> float:
    """Compute word-level Jaccard similarity between two passages."""
    tokens_a = set(re.findall(r"\w+", text_a.lower()))
    tokens_b = set(re.findall(r"\w+", text_b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return intersection / union if union > 0 else 0.0


def deduplicate_chunks(
    chunks: list[RetrievedChunk],
    overlap_threshold: float = 0.85,
) -> list[RetrievedChunk]:
    """Remove exact duplicates and high-overlap chunks within the same document version.

    Preserves chunks from different documents or distinct sections of the same document.
    """
    seen_hashes: set[str] = set()
    selected: list[RetrievedChunk] = []

    for chunk in chunks:
        # 1. Exact duplicate check (across any document)
        chash = compute_content_hash(chunk.content)
        if chash in seen_hashes:
            logger.debug("Dropping exact duplicate chunk: %s", chunk.id)
            continue

        # 2. Near-duplicate overlap check within the same document version
        is_redundant = False
        for s in selected:
            if s.document_id == chunk.document_id:
                similarity = compute_token_jaccard(s.content, chunk.content)
                if similarity >= overlap_threshold:
                    logger.debug(
                        "Dropping highly overlapping chunk %s (Jaccard %.2f >= %.2f with %s)",
                        chunk.id,
                        similarity,
                        overlap_threshold,
                        s.id,
                    )
                    is_redundant = True
                    break

        if not is_redundant:
            seen_hashes.add(chash)
            selected.append(chunk)

    return selected


def apply_diversity_selection(
    candidates: list[RetrievedChunk],
    limit: int = 5,
    mode: Literal["none", "mmr"] = "none",
    mmr_lambda: float = 0.7,
) -> list[RetrievedChunk]:
    """Apply Maximal Marginal Relevance (MMR) or passthrough selection.

    Formula:
        MMR(d) = argmax [ lambda * Rel(d) - (1 - lambda) * max_{s in S} Sim(d, s) ]
    """
    if mode != "mmr" or len(candidates) <= limit:
        return candidates[:limit]

    selected: list[RetrievedChunk] = []
    pool = list(candidates)

    # First item is the highest-ranked candidate
    first = pool.pop(0)
    selected.append(first)

    while len(selected) < limit and pool:
        best_candidate: RetrievedChunk | None = None
        best_mmr_score: float = -float("inf")
        best_index: int = -1

        for idx, candidate in enumerate(pool):
            rel_score = candidate.score
            # Maximum similarity to already selected passages
            max_sim = max(compute_token_jaccard(candidate.content, s.content) for s in selected)
            mmr_score = (mmr_lambda * rel_score) - ((1.0 - mmr_lambda) * max_sim)

            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_candidate = candidate
                best_index = idx

        if best_candidate is not None and best_index >= 0:
            selected.append(pool.pop(best_index))
        else:
            break

    # Re-assign sequential ranks
    for idx, c in enumerate(selected, start=1):
        c.rank = idx

    return selected
