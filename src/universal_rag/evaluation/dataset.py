"""Curated evaluation dataset containing multilingual queries and labeled relevance targets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationCorpusDoc:
    id: str
    content: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class EvaluationQuery:
    query_id: str
    query_text: str
    query_type: str  # "exact", "semantic", "hindi", "hinglish", "technical"
    expected_chunk_ids: set[str]


# 8 Benchmark Documents across various domains (HR, Tech, Security, Leaves)
EVALUATION_CORPUS: list[EvaluationCorpusDoc] = [
    EvaluationCorpusDoc(
        id="chunk_leave_policy_001",
        content="Document Reference: POLICY-LEAVE-2024. Full-time employees receive 20 days of paid annual vacation leave and 10 days of sick leave per year.",
        metadata={"filename": "leave_policy.pdf", "category": "hr"},
    ),
    EvaluationCorpusDoc(
        id="chunk_leave_apply_002",
        content="Leave Application Workflow: To apply for leave, navigate to the HR Portal, select 'Apply Leave', specify start and end dates, and wait for manager approval. Leave apply karne ke liye portal par jaakar submit karein.",
        metadata={"filename": "leave_policy.pdf", "category": "hr"},
    ),
    EvaluationCorpusDoc(
        id="chunk_maternity_hindi_003",
        content="मातृत्व और पितृत्व अवकाश नियम: महिला कर्मचारियों को 26 सप्ताह का सवेतन मातृत्व अवकाश (Maternity Leave) और पुरुष कर्मचारियों को 2 सप्ताह का पितृत्व अवकाश प्रदान किया जाता है।",
        metadata={"filename": "hindi_hr_rules.txt", "category": "hr"},
    ),
    EvaluationCorpusDoc(
        id="chunk_jwt_auth_004",
        content="Security Architecture: User authentication uses JSON Web Tokens (JWT) signed with HMAC-SHA256 (HS256). The Bearer token must be included in the Authorization header.",
        metadata={"filename": "security_guide.md", "category": "tech"},
    ),
    EvaluationCorpusDoc(
        id="chunk_qdrant_vector_005",
        content="Qdrant Vector Database: Chunks are stored as 1024-dimensional normalized vectors in Qdrant collections. Payload filtering enables strict tenant and dataset isolation.",
        metadata={"filename": "vector_architecture.md", "category": "tech"},
    ),
    EvaluationCorpusDoc(
        id="chunk_work_from_home_006",
        content="Remote Work Guidelines: Employees may work from home up to 2 days per week with prior manager intimation. Core hours are 10:00 AM to 5:00 PM IST.",
        metadata={"filename": "work_policy.pdf", "category": "hr"},
    ),
    EvaluationCorpusDoc(
        id="chunk_it_support_007",
        content="IT Support Portal: For laptop replacement or software license requests, submit a ticket on Jira Service Desk at it-helpdesk@company.internal.",
        metadata={"filename": "it_handbook.docx", "category": "it"},
    ),
    EvaluationCorpusDoc(
        id="chunk_travel_reimbursement_008",
        content="Business Travel & Expenses: Claims must be submitted within 30 days of travel with original receipts. Per diem meal allowance is capped at 1500 INR.",
        metadata={"filename": "travel_guidelines.pdf", "category": "finance"},
    ),
]


# 5 Test Queries spanning English, Hindi, Hinglish, Technical, and Exact Identifiers
EVALUATION_QUERIES: list[EvaluationQuery] = [
    EvaluationQuery(
        query_id="q1_exact_id",
        query_text="POLICY-LEAVE-2024 annual vacation",
        query_type="exact",
        expected_chunk_ids={"chunk_leave_policy_001"},
    ),
    EvaluationQuery(
        query_id="q2_semantic_english",
        query_text="How many days of paid time off do full time staff get?",
        query_type="semantic",
        expected_chunk_ids={"chunk_leave_policy_001"},
    ),
    EvaluationQuery(
        query_id="q3_hindi_devanagari",
        query_text="कर्मचारी मातृत्व अवकाश और पितृत्व अवकाश नियम",
        query_type="hindi",
        expected_chunk_ids={"chunk_maternity_hindi_003"},
    ),
    EvaluationQuery(
        query_id="q4_hinglish",
        query_text="leave apply karne ka workflow kya hai?",
        query_type="hinglish",
        expected_chunk_ids={"chunk_leave_apply_002"},
    ),
    EvaluationQuery(
        query_id="q5_technical_exact",
        query_text="HMAC-SHA256 JWT Bearer token authentication",
        query_type="technical",
        expected_chunk_ids={"chunk_jwt_auth_004"},
    ),
    EvaluationQuery(
        query_id="q6_multi_topic",
        query_text="paid leave policy and remote work from home guidelines",
        query_type="multi_topic",
        expected_chunk_ids={"chunk_leave_policy_001", "chunk_work_from_home_006"},
    ),
    EvaluationQuery(
        query_id="q7_unrelated_negative",
        query_text="quantum physics superconducting qubits and cryogenic circuits",
        query_type="negative",
        expected_chunk_ids=set(),
    ),
]
