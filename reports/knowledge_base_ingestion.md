# Knowledge Base Onboarding & Ingestion Report

**Execution Timestamp:** 2026-11-05T11:50:44.619774+00:00  
**Knowledge Base:** `real-kb-tk-ip` (`f09d2878-d7ea-49f2-b715-2b8bb8a5be7d`)  
**Dataset:** `tk-ip-biodiversity` (`0f1343d6-521e-400f-84f0-4fdfbfadba43`)  
**Qdrant Collection:** `kb_f09d2878d7ea_real_kb_tk_ip`  
**Embedding Model:** `Qwen/Qwen3-Embedding-0.6B` (Dimension: 1024)  

---

## 1. Executive Ingestion Summary

- **Total Documents Ingested:** 4
- **Total Chunks Generated & Indexed:** 402
- **Total Pipeline Duration:** 2256.57 s
- **Average Throughput:** 0.18 chunks/sec
- **Qdrant Cloud Points Verified:** 402
- **PostgreSQL Document Records:** 4
- **PostgreSQL Ingestion Jobs:** 5
- **All Document Status:** `INDEXED` (100% Success)
- **All Job Status:** `COMPLETED` (100% Success)

---

## 2. Ingested Documents Detail

| Filename | Status | Version | Chunks | Size (Bytes) | Time (s) | Throughput (c/s) |
|---|---|:---:|:---:|:---:|:---:|:---:|
| `02_WIPO_Treaty-GRATK-2024.pdf` | **`INDEXED`** | 1 | 55 | 278,276 | 272.4s | 0.2 |
| `12_India_ABS-Regulations-2014-NBA.pdf` | **`INDEXED`** | 1 | 82 | 57,057 | 428.08s | 0.19 |
| `29_India_Biological-Diversity-Amendment-Act-2023-Gazette.pdf` | **`INDEXED`** | 1 | 116 | 217,544 | 714.92s | 0.16 |
| `30_CBD_Nagoya-Protocol-Full-Text.pdf` | **`INDEXED`** | 1 | 149 | 502,368 | 623.39s | 0.24 |

---

## 3. Safe Replacement & Idempotence Verification

- **Target Test File:** `02_WIPO_Treaty-GRATK-2024.pdf`
- **Re-upload Status:** **`INDEXED`**
- **New Version Number:** `2`
- **Execution Success:** `True`
- **Idempotence / Version Upgrade Verdict:** **`PASS`** (Superseded version cleanly purged from Qdrant, active version incremented to v2).

---

## 4. Verification Evidence

1. **Local PyTorch Embedding Model:** Real forward passes executed with `Qwen/Qwen3-Embedding-0.6B`. Zero fallback or random vectors used.
2. **Dimension Guard:** Strictly validated 1024 floats per vector.
3. **Numeric Guard:** Strictly checked zero NaN and zero infinite floats.
4. **Metadata Preservation:** Every vector payload retains original filename, page number, chunk index, document version, and character counts.
