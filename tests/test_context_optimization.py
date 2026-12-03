"""Unit tests for context deduplication, diversity, and token budgeting."""

from universal_rag.schemas.query import RetrievedChunk
from universal_rag.services.retrieval.context_assembly import ContextAssembler, TokenEstimator
from universal_rag.services.retrieval.deduplication import (
    apply_diversity_selection,
    deduplicate_chunks,
)


def make_chunk(cid: str, content: str, doc_id: str = "doc1", score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        rank=1,
        id=cid,
        knowledge_base_id="kb1",
        dataset_id="ds1",
        document_id=doc_id,
        chunk_index=0,
        content=content,
        score=score,
        filename="handbook.pdf",
    )


def test_deduplicate_chunks_drops_exact_duplicates() -> None:
    chunks = [
        make_chunk("c1", "Exact duplicate text content across sources."),
        make_chunk("c2", "Exact duplicate text content across sources.", doc_id="doc2"),
        make_chunk("c3", "Completely unique and complementary information."),
    ]

    deduped = deduplicate_chunks(chunks)
    assert len(deduped) == 2
    assert deduped[0].id == "c1"
    assert deduped[1].id == "c3"


def test_deduplicate_chunks_drops_near_duplicates_in_same_doc() -> None:
    chunks = [
        make_chunk(
            "c1", "Employees are entitled to 20 days annual vacation leave per year.", doc_id="doc1"
        ),
        # Near-duplicate chunk from the same document with slight overlap
        make_chunk(
            "c2",
            "Employees are entitled to 20 days annual vacation leave per year for rest.",
            doc_id="doc1",
        ),
        # Similar topic but distinct document -> preserved
        make_chunk(
            "c3",
            "Employees are entitled to 20 days annual vacation leave per year for rest.",
            doc_id="doc2",
        ),
    ]

    deduped = deduplicate_chunks(chunks, overlap_threshold=0.80)
    assert len(deduped) == 2
    assert deduped[0].id == "c1"
    assert deduped[1].id == "c3"


def test_diversity_selection_mmr_balances_relevance_and_novelty() -> None:
    chunks = [
        make_chunk("c1", "Python async programming using asyncio event loops.", score=0.95),
        make_chunk("c2", "Python async programming using asyncio tasks and loops.", score=0.92),
        make_chunk("c3", "PostgreSQL connection pooling with asyncpg and SQLAlchemy.", score=0.80),
    ]

    # Without MMR, top 2 would be c1 and c2 (highly redundant)
    # With MMR (lambda=0.5), c3 brings complementary evidence and should be prioritized over c2
    selected = apply_diversity_selection(chunks, limit=2, mode="mmr", mmr_lambda=0.5)
    assert len(selected) == 2
    assert selected[0].id == "c1"
    assert selected[1].id == "c3"


def test_context_assembler_enforces_token_budget_and_preserves_attribution() -> None:
    estimator = TokenEstimator()
    assembler = ContextAssembler(estimator)

    chunks = [
        make_chunk("c1", "Short first passage with useful facts.", score=0.9),
        make_chunk("c2", "Second passage with additional context.", score=0.8),
        make_chunk(
            "c3", "Third long passage that should exceed the small budget limit.", score=0.7
        ),
    ]

    # Set tight token budget that can fit c1 and c2, but not c3
    context_str, total_tokens, tok_name, selected = assembler.assemble(
        chunks, max_context_tokens=35
    )

    assert context_str is not None
    assert total_tokens is not None and total_tokens <= 35
    assert len(selected) <= 2
    assert "### Source: handbook.pdf" in context_str
    assert "Third long passage" not in context_str
