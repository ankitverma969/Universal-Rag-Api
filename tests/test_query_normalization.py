"""Unit tests for query normalization and multilingual preservation."""

from universal_rag.services.retrieval.normalization import normalize_query


def test_normalize_query_collapses_whitespace() -> None:
    orig, norm = normalize_query("   what   is   the    policy?   ")
    assert orig == "   what   is   the    policy?   "
    assert norm == "what is the policy?"


def test_normalize_query_strips_matched_quotes() -> None:
    _, norm_double = normalize_query('"exact search phrase"')
    assert norm_double == "exact search phrase"

    _, norm_single = normalize_query("'another query'")
    assert norm_single == "another query"


def test_normalize_query_preserves_hindi_devanagari_and_matras() -> None:
    hindi_query = "कर्मचारी मातृत्व अवकाश नियम"
    _, norm = normalize_query(hindi_query)
    assert norm == hindi_query


def test_normalize_query_preserves_identifiers_and_technical_terms() -> None:
    tech_query = "POLICY-LEAVE-2024 user_id v1.0.3"
    _, norm = normalize_query(tech_query)
    assert norm == tech_query
