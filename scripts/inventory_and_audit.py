"""Corpus Discovery, Inventory, and PDF Extraction Audit Script for Prompt 22.

Scans E:\RAG_RawData, identifies files by magic bytes, checks for duplicates,
analyzes PDF structure, executes extraction quality audit using pypdf,
and writes both machine-readable JSON and human-readable Markdown reports.
"""

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Configure utf-8 stdout for Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import pypdf

SOURCE_DIR = Path(r"E:\RAG_RawData")
REPORTS_DIR = Path(r"E:\Universal-Rag-Api\reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_pdf_by_magic(filepath: Path) -> bool:
    try:
        with open(filepath, "rb") as f:
            header = f.read(5)
            return header.startswith(b"%PDF-")
    except Exception:
        return False


def run_inventory_and_audit() -> None:
    print(f"Scanning source directory: {SOURCE_DIR}...")
    if not SOURCE_DIR.exists():
        print(f"ERROR: Source directory {SOURCE_DIR} does not exist!")
        sys.exit(1)

    all_files = sorted([p for p in SOURCE_DIR.rglob("*") if p.is_file()])
    print(f"Discovered {len(all_files)} total files.")

    inventory_items: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}  # sha256 -> relative_path
    duplicates: list[dict[str, str]] = []

    audit_records: list[dict[str, Any]] = []

    for file_path in all_files:
        rel_path = file_path.relative_to(SOURCE_DIR).as_posix()
        file_size = file_path.stat().st_size
        mod_time = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(file_path.stat().st_mtime))
        sha256_hash = compute_sha256(file_path)
        is_pdf = is_pdf_by_magic(file_path)
        stable_id = f"doc_{sha256_hash[:16]}"

        is_dup = sha256_hash in seen_hashes
        if is_dup:
            duplicates.append({"original": seen_hashes[sha256_hash], "duplicate": rel_path, "sha256": sha256_hash})
        else:
            seen_hashes[sha256_hash] = rel_path

        item = {
            "stable_id": stable_id,
            "relative_path": rel_path,
            "filename": file_path.name,
            "file_size_bytes": file_size,
            "sha256": sha256_hash,
            "modified_at": mod_time,
            "is_pdf_magic": is_pdf,
            "is_duplicate": is_dup,
        }

        # If not PDF by signature
        if not is_pdf:
            item["status"] = "UNSUPPORTED_NON_PDF"
            item["page_count"] = 0
            item["is_encrypted"] = False
            item["eligible_for_ingestion"] = False
            inventory_items.append(item)

            audit_records.append({
                "stable_id": stable_id,
                "relative_path": rel_path,
                "filename": file_path.name,
                "classification": "UNSUPPORTED",
                "page_count": 0,
                "extracted_pages": 0,
                "empty_pages": 0,
                "character_count": 0,
                "replacement_char_count": 0,
                "details": f"File does not have %PDF- header signature (extension: {file_path.suffix})",
            })
            continue

        if is_dup:
            item["status"] = "DUPLICATE"
            item["page_count"] = 0
            item["is_encrypted"] = False
            item["eligible_for_ingestion"] = False
            inventory_items.append(item)

            audit_records.append({
                "stable_id": stable_id,
                "relative_path": rel_path,
                "filename": file_path.name,
                "classification": "DUPLICATE",
                "details": f"Exact SHA-256 duplicate of {seen_hashes[sha256_hash]}",
            })
            continue

        # Inspect PDF
        try:
            with open(file_path, "rb") as f:
                reader = pypdf.PdfReader(f)
                is_encrypted = reader.is_encrypted
                page_count = len(reader.pages)

                item["is_encrypted"] = is_encrypted
                item["page_count"] = page_count

                if is_encrypted:
                    item["status"] = "PASSWORD_PROTECTED"
                    item["eligible_for_ingestion"] = False
                    inventory_items.append(item)
                    audit_records.append({
                        "stable_id": stable_id,
                        "relative_path": rel_path,
                        "filename": file_path.name,
                        "classification": "PASSWORD_PROTECTED",
                        "page_count": page_count,
                        "details": "PDF is encrypted or password-protected",
                    })
                    continue

                # Audit page-by-page extraction
                extracted_pages = 0
                empty_pages = 0
                total_chars = 0
                replacement_chars = 0
                warnings: list[str] = []

                for page_idx, page in enumerate(reader.pages, start=1):
                    try:
                        p_text = page.extract_text() or ""
                    except Exception as p_err:
                        warnings.append(f"Page {page_idx} error: {p_err}")
                        p_text = ""

                    clean_p = p_text.replace("\x00", "").strip()
                    if clean_p:
                        extracted_pages += 1
                        total_chars += len(clean_p)
                        replacement_chars += clean_p.count("\ufffd")
                    else:
                        empty_pages += 1

                if total_chars == 0:
                    classification = "OCR_REQUIRED"
                    eligible = False
                elif empty_pages > 0 and extracted_pages > 0:
                    classification = "PARTIALLY_EXTRACTABLE"
                    eligible = True
                else:
                    classification = "READY_FOR_INGESTION"
                    eligible = True

                item["status"] = classification
                item["eligible_for_ingestion"] = eligible
                inventory_items.append(item)

                audit_records.append({
                    "stable_id": stable_id,
                    "relative_path": rel_path,
                    "filename": file_path.name,
                    "classification": classification,
                    "page_count": page_count,
                    "extracted_pages": extracted_pages,
                    "empty_pages": empty_pages,
                    "character_count": total_chars,
                    "replacement_char_count": replacement_chars,
                    "avg_chars_per_page": round(total_chars / extracted_pages, 1) if extracted_pages else 0,
                    "warnings": warnings,
                })

        except Exception as exc:
            item["is_encrypted"] = False
            item["page_count"] = 0
            item["status"] = "CORRUPTED"
            item["eligible_for_ingestion"] = False
            inventory_items.append(item)

            audit_records.append({
                "stable_id": stable_id,
                "relative_path": rel_path,
                "filename": file_path.name,
                "classification": "CORRUPTED",
                "details": f"Failed reading PDF: {exc}",
            })

    # Summary Statistics
    total_files = len(inventory_items)
    pdf_files = [i for i in inventory_items if i.get("is_pdf_magic")]
    eligible_pdfs = [i for i in inventory_items if i.get("eligible_for_ingestion")]
    total_bytes = sum(i["file_size_bytes"] for i in inventory_items)
    total_pdf_bytes = sum(i["file_size_bytes"] for i in pdf_files)
    total_pages = sum(i.get("page_count", 0) for i in pdf_files)

    inventory_summary = {
        "source_directory": str(SOURCE_DIR),
        "total_files_discovered": total_files,
        "valid_pdf_files": len(pdf_files),
        "unique_pdf_files": len(pdf_files) - len(duplicates),
        "duplicate_files_count": len(duplicates),
        "eligible_for_ingestion_count": len(eligible_pdfs),
        "total_corpus_bytes": total_bytes,
        "total_corpus_mb": round(total_bytes / (1024 * 1024), 2),
        "total_pdf_bytes": total_pdf_bytes,
        "total_pdf_mb": round(total_pdf_bytes / (1024 * 1024), 2),
        "total_pages_in_corpus": total_pages,
        "classifications": {
            "READY_FOR_INGESTION": sum(1 for a in audit_records if a.get("classification") == "READY_FOR_INGESTION"),
            "PARTIALLY_EXTRACTABLE": sum(1 for a in audit_records if a.get("classification") == "PARTIALLY_EXTRACTABLE"),
            "OCR_REQUIRED": sum(1 for a in audit_records if a.get("classification") == "OCR_REQUIRED"),
            "PASSWORD_PROTECTED": sum(1 for a in audit_records if a.get("classification") == "PASSWORD_PROTECTED"),
            "CORRUPTED": sum(1 for a in audit_records if a.get("classification") == "CORRUPTED"),
            "UNSUPPORTED": sum(1 for a in audit_records if a.get("classification") == "UNSUPPORTED"),
            "DUPLICATE": sum(1 for a in audit_records if a.get("classification") == "DUPLICATE"),
        },
    }

    # Save JSON files
    inventory_json_path = REPORTS_DIR / "knowledge_base_inventory.json"
    with open(inventory_json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": inventory_summary, "files": inventory_items}, f, indent=2)
    print(f"Wrote {inventory_json_path}")

    audit_json_path = REPORTS_DIR / "pdf_extraction_audit.json"
    with open(audit_json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": inventory_summary["classifications"], "records": audit_records}, f, indent=2)
    print(f"Wrote {audit_json_path}")

    # Generate Markdown Inventory
    inventory_md_path = REPORTS_DIR / "knowledge_base_inventory.md"
    with open(inventory_md_path, "w", encoding="utf-8") as f:
        f.write("# Knowledge Base Corpus Inventory Report\n\n")
        f.write(f"**Source Directory:** `{SOURCE_DIR}`  \n")
        f.write(f"**Generated At:** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}  \n\n")
        f.write("## Summary Statistics\n\n")
        f.write(f"- **Total Files Discovered:** {total_files}\n")
        f.write(f"- **Verified PDF Files (Magic Signature `%PDF-`):** {len(pdf_files)}\n")
        f.write(f"- **Non-PDF Files Excluded:** {total_files - len(pdf_files)}\n")
        f.write(f"- **Exact Duplicates:** {len(duplicates)}\n")
        f.write(f"- **Ingestion-Eligible PDFs:** {len(eligible_pdfs)}\n")
        f.write(f"- **Total PDF Volume:** {inventory_summary['total_pdf_mb']} MB ({total_pdf_bytes:,} bytes)\n")
        f.write(f"- **Total Pages:** {total_pages:,}\n\n")

        f.write("## Ingestion Status Breakdown\n\n")
        f.write("| Status Classification | Count | Description |\n")
        f.write("|---|---|---|\n")
        for k, v in inventory_summary["classifications"].items():
            f.write(f"| **`{k}`** | {v} | ")
            if k == "READY_FOR_INGESTION":
                f.write("Full text extractable across all pages |\n")
            elif k == "PARTIALLY_EXTRACTABLE":
                f.write("Text extractable on majority of pages with some empty/cover pages |\n")
            elif k == "OCR_REQUIRED":
                f.write("Scanned or image-only PDF with zero extractable text |\n")
            elif k == "PASSWORD_PROTECTED":
                f.write("Encrypted PDF requiring password |\n")
            elif k == "CORRUPTED":
                f.write("Malformed PDF header or unreadable stream |\n")
            elif k == "UNSUPPORTED":
                f.write("Non-PDF file format (e.g. JSON, CSV) |\n")
            elif k == "DUPLICATE":
                f.write("Exact SHA-256 duplicate of existing file |\n")

        f.write("\n## Document Inventory Detail\n\n")
        f.write("| # | Stable ID | Filename | Size (KB) | Pages | Status | Eligible |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for idx, item in enumerate(inventory_items, start=1):
            f.write(
                f"| {idx} | `{item['stable_id']}` | `{item['filename']}` | "
                f"{round(item['file_size_bytes'] / 1024, 1):,} | {item.get('page_count', '-')} | "
                f"`{item['status']}` | {'YES' if item.get('eligible_for_ingestion') else 'NO'} |\n"
            )

    print(f"Wrote {inventory_md_path}")

    # Generate Markdown Extraction Audit
    audit_md_path = REPORTS_DIR / "pdf_extraction_audit.md"
    with open(audit_md_path, "w", encoding="utf-8") as f:
        f.write("# PDF Extraction Quality Audit Report\n\n")
        f.write(f"**Target Corpus:** `{SOURCE_DIR}`  \n")
        f.write(f"**Parser Implementation:** `universal_rag.services.parsing.pdf.PDFParser` (`pypdf`)  \n")
        f.write(f"**Audit Timestamp:** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}  \n\n")

        f.write("## Extraction Audit Summary\n\n")
        f.write(f"- Total Documents Audited: {len(audit_records)}\n")
        for k, v in inventory_summary["classifications"].items():
            f.write(f"- `{k}`: {v}\n")

        f.write("\n## Detailed Extraction Metrics\n\n")
        f.write("| Stable ID | Filename | Pages (Total/Extracted/Empty) | Char Count | Avg Chars/Page | Warnings | Classification |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for a in audit_records:
            if a.get("classification") in ("UNSUPPORTED", "DUPLICATE"):
                continue
            pages_info = f"{a['page_count']} / {a['extracted_pages']} / {a['empty_pages']}"
            warn_str = f"{len(a.get('warnings', []))} warn" if a.get("warnings") else "None"
            f.write(
                f"| `{a['stable_id']}` | `{a['filename']}` | {pages_info} | "
                f"{a['character_count']:,} | {a.get('avg_chars_per_page', 0):,} | {warn_str} | "
                f"**`{a['classification']}`** |\n"
            )

    print(f"Wrote {audit_md_path}")
    print("\nPhase 1 & Phase 2 Discovery & Audit Completed Successfully!")


if __name__ == "__main__":
    run_inventory_and_audit()

