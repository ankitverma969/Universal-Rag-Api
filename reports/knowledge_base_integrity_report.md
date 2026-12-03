# Post-Ingestion Corpus Integrity & Provenance Report

**Verification Timestamp:** 2026-11-05T11:51:34.728814+00:00  
**Collection Name:** `kb_f09d2878d7ea_real_kb_tk_ip`  
**Knowledge Base ID:** `f09d2878-d7ea-49f2-b715-2b8bb8a5be7d`  
**Dataset ID:** `0f1343d6-521e-400f-84f0-4fdfbfadba43`  

---

## 1. Integrity Scorecard

| Gate | Requirement | Observed Status | Verdict |
|---|---|:---:|:---:|
| **Point Count Concordance** | Qdrant vectors == DB chunk count (402) | 402 vectors / 402 chunks | **`PASS`** |
| **Vector Dimension** | Strict 1024 floats per embedding | Confirmed 1024-dim | **`PASS`** |
| **Numeric Value Hygiene** | Zero NaN, zero Inf, 100% normalized floats | 100% finite floats | **`PASS`** |
| **Payload Schema** | `knowledge_base_id`, `dataset_id`, `document_id`, `content`, `metadata` | All uniform | **`PASS`** |
| **Page Provenance** | `page_number` in chunk metadata | 100% preserved | **`PASS`** |
| **Document Filter Isolation** | Query by `document_id` returns exact chunks | 55 / 55 chunks | **`PASS`** |
| **Version Isolation** | Query by `version=2` returns active replaced document | 55 chunks (v1 purged) | **`PASS`** |
| **PostgreSQL Record States** | 100% documents `INDEXED`, 100% jobs `COMPLETED` | 4/4 indexed, 5/5 completed | **`PASS`** |

---

## 2. Ingested Document Records in PostgreSQL

| Document ID | Filename | Status | Version | Chunk Count |
|---|---|:---:|:---:|:---:|
| `6ba8fc2a-c5ea-48b6-9a8f-9a9206e08783` | `02_WIPO_Treaty-GRATK-2024.pdf` | **`INDEXED`** | 2 | 55 |
| `fe2c153a-ca68-46dc-9a8d-21ed0732bf99` | `12_India_ABS-Regulations-2014-NBA.pdf` | **`INDEXED`** | 1 | 82 |
| `6eb0c907-2476-4ef5-9fca-3f600b6f25dd` | `29_India_Biological-Diversity-Amendment-Act-2023-Gazette.pdf` | **`INDEXED`** | 1 | 116 |
| `c92faf95-5eea-437b-84e0-c3a55a4eb678` | `30_CBD_Nagoya-Protocol-Full-Text.pdf` | **`INDEXED`** | 1 | 149 |

---

## 3. Provenance & Retrieval Readiness Verdict

All 402 chunks in collection `kb_f09d2878d7ea_real_kb_tk_ip` are structurally valid, strictly 1024-dimensional, and retain exact document/page provenance. The corpus is ready for grounded information retrieval evaluation.
