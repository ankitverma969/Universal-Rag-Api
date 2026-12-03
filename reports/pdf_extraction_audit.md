# PDF Extraction Quality Audit Report

**Target Corpus:** `E:\RAG_RawData`  
**Parser Implementation:** `universal_rag.services.parsing.pdf.PDFParser` (`pypdf`)  
**Audit Timestamp:** 2026-11-05 10:47:35 UTC  

## Extraction Audit Summary

- Total Documents Audited: 34
- `READY_FOR_INGESTION`: 19
- `PARTIALLY_EXTRACTABLE`: 13
- `OCR_REQUIRED`: 0
- `PASSWORD_PROTECTED`: 0
- `CORRUPTED`: 0
- `UNSUPPORTED`: 2
- `DUPLICATE`: 0

## Detailed Extraction Metrics

| Stable ID | Filename | Pages (Total/Extracted/Empty) | Char Count | Avg Chars/Page | Warnings | Classification |
|---|---|---|---|---|---|---|
| `doc_f7708c0c965f7e00` | `01_IP-India_Biotech-Patent-Examination-Guidelines-2026.pdf` | 49 / 49 / 0 | 101,758 | 2,076.7 | None | **`READY_FOR_INGESTION`** |
| `doc_1b898fd1a1655cd3` | `02_WIPO_Treaty-GRATK-2024.pdf` | 10 / 10 / 0 | 21,212 | 2,121.2 | None | **`READY_FOR_INGESTION`** |
| `doc_1e0b8f74c42f6043` | `03_WIPO_Revised-Provisions-TK-Protection.pdf` | 58 / 58 / 0 | 131,305 | 2,263.9 | None | **`READY_FOR_INGESTION`** |
| `doc_6817d6dce0b2c69b` | `04_WIPO_Glossary-TK-TCE-GR.pdf` | 48 / 48 / 0 | 178,523 | 3,719.2 | None | **`READY_FOR_INGESTION`** |
| `doc_03cca72cd36d9bd8` | `05_WIPO_Draft-TK-Instrument-IC52.pdf` | 34 / 34 / 0 | 56,226 | 1,653.7 | None | **`READY_FOR_INGESTION`** |
| `doc_4c289ae43371a45f` | `06_WIPO_ABS-Contracts-IP-Guidelines.pdf` | 43 / 43 / 0 | 138,297 | 3,216.2 | None | **`READY_FOR_INGESTION`** |
| `doc_19148cfc045dd804` | `07_WIPO_Indian-TKDL-PCT-Presentation.pdf` | 22 / 22 / 0 | 9,749 | 443.1 | None | **`READY_FOR_INGESTION`** |
| `doc_8a818ff40fe53e49` | `08_WHO_Global-TM-Strategy-2025-2034.pdf` | 38 / 36 / 2 | 69,803 | 1,939.0 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_3df5f5361b3213ad` | `09_WHO_TM-Strategy-2014-2023.pdf` | 78 / 73 / 5 | 154,298 | 2,113.7 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_7caaa4fdacf6610e` | `10_WHO_Benchmarks-Practice-Ayurveda.pdf` | 100 / 94 / 6 | 232,246 | 2,470.7 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_45b1837895f6a9c9` | `11_WHO_Benchmarks-Training-Ayurveda.pdf` | 76 / 73 / 3 | 191,825 | 2,627.7 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_f973db95c8ab5367` | `12_India_ABS-Regulations-2014-NBA.pdf` | 12 / 12 / 0 | 30,406 | 2,533.8 | None | **`READY_FOR_INGESTION`** |
| `doc_34bc9a7041dd7210` | `13_API-Part-II-Vol-I-Formulations-FULL.pdf` | 335 / 331 / 4 | 644,542 | 1,947.3 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_0ddff656fae5c488` | `14_API-Part-I-Vol-VII-Metals-Minerals.pdf` | 212 / 205 / 7 | 284,871 | 1,389.6 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_5f7ef5c0dc71c4bb` | `15_Ayush-Annual-Report-2024-25.pdf` | 215 / 211 / 4 | 354,794 | 1,681.5 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_1b5fa447bc3b4bbe` | `16_WHO_Global-Report-TCM-2019.pdf` | 228 / 226 / 2 | 639,498 | 2,829.6 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_4b19a58a2416850c` | `17_WHO_QC-Methods-Herbal-Materials.pdf` | 187 / 184 / 3 | 408,342 | 2,219.2 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_5a11d4abcee11116` | `18_WHO_Safety-Monitoring-Herbal-Medicines.pdf` | 82 / 78 / 4 | 184,388 | 2,363.9 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_e6c8ce92c8021700` | `19_WHO_Assessing-Quality-Herbal-Medicines.pdf` | 118 / 114 / 4 | 268,728 | 2,357.3 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_bace29da20092da3` | `20_WHO_Nagoya-Protocol-Implementation-Study.pdf` | 29 / 29 / 0 | 83,227 | 2,869.9 | None | **`READY_FOR_INGESTION`** |
| `doc_44c69115d9471544` | `21_India_Biological-Diversity-Act-2002.pdf` | 156 / 153 / 3 | 382,335 | 2,498.9 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_ec0e08da92bdf90d` | `22_India_Patents-Act-1970.pdf` | 133 / 133 / 0 | 378,867 | 2,848.6 | None | **`READY_FOR_INGESTION`** |
| `doc_cfb69cd9a531557b` | `23_WIPO_IGC37-INF7-TK-Resources.pdf` | 48 / 48 / 0 | 173,612 | 3,616.9 | None | **`READY_FOR_INGESTION`** |
| `doc_be0fa8f623b9f5fb` | `24_WIPO_IGC44-8-TK-Databases.pdf` | 8 / 8 / 0 | 26,950 | 3,368.8 | None | **`READY_FOR_INGESTION`** |
| `doc_229466de4ab5aef4` | `25_WIPO_Sui-Generis-TK-Protection-Note.pdf` | 25 / 25 / 0 | 67,771 | 2,710.8 | None | **`READY_FOR_INGESTION`** |
| `doc_7776a89581b1fb6d` | `26_CBD_Nagoya-Awareness-TK-GR.pdf` | 16 / 16 / 0 | 58,630 | 3,664.4 | None | **`READY_FOR_INGESTION`** |
| `doc_c2fa1eb7252b9ca2` | `27_India_GCP-ASU-Guidelines-2013.pdf` | 114 / 114 / 0 | 188,957 | 1,657.5 | None | **`READY_FOR_INGESTION`** |
| `doc_5191313030281f1c` | `28_India_GI-Act-1999.pdf` | 28 / 28 / 0 | 103,589 | 3,699.6 | None | **`READY_FOR_INGESTION`** |
| `doc_03af902a2b3ea88b` | `29_India_Biological-Diversity-Amendment-Act-2023-Gazette.pdf` | 15 / 15 / 0 | 42,554 | 2,836.9 | None | **`READY_FOR_INGESTION`** |
| `doc_cdbd496bd361317d` | `30_CBD_Nagoya-Protocol-Full-Text.pdf` | 15 / 15 / 0 | 56,722 | 3,781.5 | None | **`READY_FOR_INGESTION`** |
| `doc_5893ca4a3de20135` | `31_WIPO_Documenting-TK-Toolkit-2017.pdf` | 40 / 36 / 4 | 113,194 | 3,144.3 | None | **`PARTIALLY_EXTRACTABLE`** |
| `doc_09f57628d5cc4165` | `32_WHO_Good-Herbal-Processing-Practices-TRS1010.pdf` | 72 / 72 / 0 | 159,731 | 2,218.5 | None | **`READY_FOR_INGESTION`** |
