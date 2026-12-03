"""Local filesystem durable document storage implementation."""

import hashlib
import logging
import re
import uuid
from pathlib import Path
from typing import BinaryIO

from universal_rag.core.errors import NotFoundError, StorageError, ValidationError
from universal_rag.services.storage.base import BaseDocumentStorage, StorageMetadata

logger = logging.getLogger(__name__)

CHUNK_BUFFER_SIZE = 64 * 1024  # 64 KB read buffer


WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class LocalStorage(BaseDocumentStorage):
    """Stores raw documents on the local filesystem with path-traversal protection."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_key(self, storage_key: str) -> Path:
        """Resolve storage key to an absolute path, ensuring it stays within base_dir."""
        # Forbid absolute paths, drive-relative paths, and NTFS Alternate Data Streams
        if (
            ":" in storage_key
            or storage_key.startswith(("/", "\\"))
            or Path(storage_key).is_absolute()
        ):
            raise StorageError(
                "Access denied: path traversal attempt detected.",
                details={"storage_key": storage_key},
            )

        # Normalize forward/back slashes
        clean_key = storage_key.replace("\\", "/").strip("/")

        # Reject Windows reserved system device names (e.g. CON, NUL, AUX)
        for part in Path(clean_key).parts:
            stem = part.split(".")[0].upper()
            if stem in WINDOWS_RESERVED_NAMES:
                raise StorageError(
                    "Access denied: reserved system device name detected.",
                    details={"storage_key": storage_key, "part": part},
                )

        target_path = (self.base_dir / clean_key).resolve()
        if not target_path.is_relative_to(self.base_dir):
            raise StorageError(
                "Access denied: path traversal attempt detected.",
                details={"storage_key": storage_key},
            )
        return target_path

    async def save_file(
        self,
        stream: BinaryIO,
        filename: str,
        dataset_id: uuid.UUID,
        max_size_bytes: int,
        content_type: str,
    ) -> StorageMetadata:
        """Stream and save file content durably while computing SHA256 and enforcing limits."""
        # Sanitize filename for display/suffix only (never use client path directly)
        raw_stem = Path(filename).stem
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_stem)[:50]
        ext = Path(filename).suffix.lower()

        # Generate server-managed storage key
        unique_id = uuid.uuid4().hex
        storage_key = f"{dataset_id}/{unique_id}_{safe_stem}{ext}"
        target_path = self._resolve_key(storage_key)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        hasher = hashlib.sha256()
        total_bytes = 0

        try:
            with open(target_path, "wb") as f_out:
                while True:
                    chunk = stream.read(CHUNK_BUFFER_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_size_bytes:
                        raise ValidationError(
                            f"File exceeds maximum allowed upload size of {max_size_bytes} bytes.",
                            details={
                                "max_size_bytes": max_size_bytes,
                                "bytes_read": total_bytes,
                                "filename": filename,
                            },
                        )
                    hasher.update(chunk)
                    f_out.write(chunk)

            if total_bytes == 0:
                raise ValidationError(
                    f"File '{filename}' is empty (0 bytes). Empty documents cannot be ingested.",
                    details={"filename": filename},
                )

        except Exception:
            # Compensating cleanup on write failure or limit violation
            if target_path.exists():
                try:
                    target_path.unlink()
                except OSError as cleanup_err:
                    logger.warning(
                        "Failed cleaning up aborted file %s: %s", target_path, cleanup_err
                    )
            raise

        checksum = hasher.hexdigest()
        return StorageMetadata(
            storage_key=storage_key,
            file_size_bytes=total_bytes,
            sha256_checksum=checksum,
            content_type=content_type,
        )

    def get_file_stream(self, storage_key: str) -> BinaryIO:
        """Open and return a binary read stream for a stored document."""
        target_path = self._resolve_key(storage_key)
        if not target_path.is_file():
            raise NotFoundError("Stored document file", storage_key)
        try:
            return open(target_path, "rb")  # noqa: SIM115
        except Exception as exc:
            raise StorageError(
                f"Failed to read file from storage: {exc}",
                details={"storage_key": storage_key},
            ) from exc

    async def delete_file(self, storage_key: str) -> bool:
        """Delete stored document file if it exists."""
        try:
            target_path = self._resolve_key(storage_key)
            if target_path.is_file():
                target_path.unlink()
                return True
            return False
        except Exception as exc:
            logger.error("Failed to delete file for key %s: %s", storage_key, exc)
            return False

    def file_exists(self, storage_key: str) -> bool:
        """Check if file exists in storage."""
        try:
            target_path = self._resolve_key(storage_key)
            return target_path.is_file()
        except Exception:
            return False
