"""Integration test safety policy and target validation.

Ensures test runners fail closed and never execute destructive database or
vector store operations against non-disposable or production targets.
"""

import logging
import re
from urllib.parse import urlparse

from universal_rag.core.errors import AppError

logger = logging.getLogger(__name__)

# Cloud and managed database host indicators that are forbidden for destructive tests
DISALLOWED_HOST_PATTERNS = [
    r"supabase\.(co|com)",
    r"pooler\.supabase\.com",
    r"neon\.tech",
    r"rds\.amazonaws\.com",
    r"azure\.com",
    r"database\.windows\.net",
    r"render\.com",
    r"cockroachlabs\.cloud",
    r"cleardb\.com",
]

# Database names that must never be treated as disposable
DISALLOWED_DB_NAMES = {
    "postgres",
    "production",
    "prod",
    "main",
    "master",
    "app",
    "rag",
    "universal_rag",
    "defaultdb",
}

# Required markers for safe disposable test databases
SAFE_DB_NAME_MARKERS = ["test", "disposable", "sandbox", "mock"]

# Safe Qdrant test collection prefixes
ALLOWED_TEST_COLLECTION_PREFIXES = ("test_", "disposable_")


class SafetyViolationError(AppError):
    """Raised when an operation targets an unsafe or disallowed database or collection."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(message=message, details=details or {}, status_code=500)


def sanitize_database_url(url: str) -> str:
    """Mask credentials in database connection string for safe logging and error reporting."""
    if not url:
        return "<unset>"
    return re.sub(r"://([^:]+):([^@]+)@", r"://\1:********@", url)


def validate_disposable_database_url(url: str, allow_remote: bool = False) -> None:
    """Validate that the target database URL points strictly to a disposable test database.

    Raises SafetyViolationError if the URL violates safety policy.
    """
    if not url or not url.strip():
        raise SafetyViolationError("Database URL is empty or unset.")

    clean_url = url.strip()
    safe_display = sanitize_database_url(clean_url)

    # Standardize scheme for urllib parsing
    norm_url = clean_url
    if norm_url.startswith("postgresql+asyncpg://"):
        norm_url = norm_url.replace("postgresql+asyncpg://", "postgresql://", 1)

    try:
        parsed = urlparse(norm_url)
    except Exception as exc:
        raise SafetyViolationError(
            f"Failed parsing database URL ({safe_display}): {exc}",
            details={"url": safe_display},
        ) from exc

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise SafetyViolationError(
            f"Database URL ({safe_display}) contains no hostname.",
            details={"url": safe_display},
        )

    # 1. Reject disallowed cloud/managed hosting providers
    for pattern in DISALLOWED_HOST_PATTERNS:
        if re.search(pattern, hostname, re.IGNORECASE):
            raise SafetyViolationError(
                f"Disallowed target host detected: '{hostname}' matches protected cloud provider pattern. "
                "Destructive operations against cloud databases are forbidden.",
                details={"host": hostname, "matched_pattern": pattern},
            )

    # 2. Hostname isolation: must be local/loopback unless explicit remote testing allowed
    is_local = hostname in ("localhost", "127.0.0.1", "::1", "db-test", "postgres-test")
    if not is_local and not allow_remote:
        raise SafetyViolationError(
            f"Non-local database host '{hostname}' rejected. "
            "Disposable test suites require a local database instance (localhost / 127.0.0.1).",
            details={"host": hostname},
        )

    # 3. Database name inspection
    db_name = parsed.path.lstrip("/").lower()
    if not db_name:
        raise SafetyViolationError(
            f"Database URL ({safe_display}) does not specify a target database name.",
            details={"url": safe_display},
        )

    # 4. Reject production and default database names
    if db_name in DISALLOWED_DB_NAMES:
        raise SafetyViolationError(
            f"Database name '{db_name}' is a protected/production name. "
            "Tests must target an isolated database with an explicit test prefix/suffix.",
            details={"database_name": db_name},
        )

    # 5. Require disposable indicator in the database name itself (not query params or username)
    if not any(marker in db_name for marker in SAFE_DB_NAME_MARKERS):
        raise SafetyViolationError(
            f"Database name '{db_name}' does not contain required disposable markers "
            f"({SAFE_DB_NAME_MARKERS}). Refusing destructive test setup.",
            details={"database_name": db_name, "required_markers": SAFE_DB_NAME_MARKERS},
        )


def validate_disposable_qdrant_collection(collection_name: str) -> None:
    """Validate that the target Qdrant collection is dedicated and disposable for testing.

    Protects production collections (e.g., 'rag_chunks', 'documents') from accidental deletion.
    """
    if not collection_name or not collection_name.strip():
        raise SafetyViolationError("Collection name is empty.")

    clean_name = collection_name.strip()
    if not any(clean_name.startswith(prefix) for prefix in ALLOWED_TEST_COLLECTION_PREFIXES):
        raise SafetyViolationError(
            f"Collection '{clean_name}' is not an authorized disposable test collection. "
            f"Test collections must start with one of: {ALLOWED_TEST_COLLECTION_PREFIXES}",
            details={"collection_name": clean_name},
        )
