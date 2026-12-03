"""Unit and regression tests for integration safety guards and fail-closed policies.

Verifies:
- Live services are never accidentally targeted by unit test runs.
- Misleading database URLs (with 'test' in query params, username, or path) are rejected.
- Cloud hosted providers (Supabase, Neon, AWS RDS, Azure) fail closed.
- Production and default database names are blocked.
- Credentials and passwords are masked at all times.
- Qdrant collection safety prohibits deleting non-disposable collections.
"""

import pytest

from universal_rag.core.safety import (
    SafetyViolationError,
    sanitize_database_url,
    validate_disposable_database_url,
    validate_disposable_qdrant_collection,
)


def test_sanitize_database_url_masks_passwords() -> None:
    """Ensure credentials are fully stripped/masked in connection strings."""
    url = "postgresql+asyncpg://admin_user:SuperSecretPassword123!@localhost:5432/my_test_db"
    sanitized = sanitize_database_url(url)
    assert "SuperSecretPassword123!" not in sanitized
    assert "admin_user:********@" in sanitized

    # Empty url handling
    assert sanitize_database_url("") == "<unset>"


def test_validate_disposable_database_url_accepts_valid_local_test_db() -> None:
    """Valid local test databases must pass validation."""
    valid_urls = [
        "postgresql+asyncpg://postgres:pass@localhost:5432/universal_rag_test",
        "postgresql://test_user:pass@127.0.0.1:5432/disposable_rag_db",
        "postgresql://postgres:pass@localhost:5432/sandbox_app",
        "postgresql+asyncpg://postgres:pass@db-test:5432/mock_knowledge",
    ]
    for url in valid_urls:
        # Must not raise
        validate_disposable_database_url(url)


def test_validate_disposable_database_url_rejects_empty_and_no_host() -> None:
    """Empty strings or invalid URLs without host fail closed."""
    with pytest.raises(SafetyViolationError, match="empty or unset"):
        validate_disposable_database_url("")

    with pytest.raises(SafetyViolationError, match="empty or unset"):
        validate_disposable_database_url("   ")

    with pytest.raises(SafetyViolationError, match="contains no hostname"):
        validate_disposable_database_url("postgresql:///test_db")


def test_validate_disposable_database_url_rejects_cloud_providers() -> None:
    """Cloud hosts must be rejected even if the database has 'test' in the name."""
    cloud_urls = [
        "postgresql://user:pass@db.xyz.supabase.co:5432/rag_test_db",
        "postgresql://user:pass@pooler.supabase.com:6543/disposable_db",
        "postgresql://admin:secret@ep-cool-fog-123.us-east-2.aws.neon.tech/test_db",
        "postgresql://prod_user:secret@my-cluster.cluster-xyz.us-east-1.rds.amazonaws.com:5432/test_rag",
        "postgresql://user:pass@app-db.database.windows.net:1433/test_db",
        "postgresql://user:pass@dpg-abc-a.oregon-postgres.render.com/test_db",
    ]
    for url in cloud_urls:
        with pytest.raises(SafetyViolationError, match="Disallowed target host detected"):
            validate_disposable_database_url(url)


def test_validate_disposable_database_url_rejects_misleading_query_params() -> None:
    """Targeting production host with ?test=1 in query parameter must be rejected."""
    misleading_urls = [
        "postgresql://user:pass@db.xyz.supabase.co:5432/postgres?test=true",
        "postgresql://user:pass@localhost:5432/production?environment=test",
        "postgresql://user:pass@localhost:5432/postgres?app=disposable_test",
    ]
    for url in misleading_urls:
        with pytest.raises(SafetyViolationError):
            validate_disposable_database_url(url)


def test_validate_disposable_database_url_rejects_misleading_username() -> None:
    """Username containing 'test' pointing to production db name must be rejected."""
    url = "postgresql://test_runner:pass@localhost:5432/postgres"
    with pytest.raises(SafetyViolationError, match="protected/production name"):
        validate_disposable_database_url(url)


def test_validate_disposable_database_url_rejects_protected_db_names() -> None:
    """Names like 'postgres', 'production', 'main' are strictly forbidden."""
    protected_names = [
        "postgres",
        "production",
        "prod",
        "main",
        "master",
        "app",
        "rag",
        "universal_rag",
    ]
    for name in protected_names:
        url = f"postgresql://user:pass@localhost:5432/{name}"
        with pytest.raises(SafetyViolationError, match="protected/production name"):
            validate_disposable_database_url(url)


def test_validate_disposable_database_url_rejects_missing_disposable_marker() -> None:
    """Database name on localhost without a disposable marker is rejected."""
    url = "postgresql://user:pass@localhost:5432/customer_data_lake"
    with pytest.raises(SafetyViolationError, match="does not contain required disposable markers"):
        validate_disposable_database_url(url)


def test_validate_disposable_qdrant_collection() -> None:
    """Qdrant collection safety check allows test prefixes and rejects production names."""
    # Allowed
    validate_disposable_qdrant_collection("test_rag_vectors")
    validate_disposable_qdrant_collection("test_e2e_12345")
    validate_disposable_qdrant_collection("disposable_collection_abc")

    # Forbidden
    with pytest.raises(SafetyViolationError, match="not an authorized disposable test collection"):
        validate_disposable_qdrant_collection("rag_chunks")

    with pytest.raises(SafetyViolationError, match="not an authorized disposable test collection"):
        validate_disposable_qdrant_collection("production_vectors")

    with pytest.raises(SafetyViolationError, match="empty"):
        validate_disposable_qdrant_collection("")


def test_safety_guard_rejects_project_configured_database_url() -> None:
    """Ensure safety guard strictly refuses the project's configured DATABASE_URL from .env."""
    from universal_rag.config import get_settings

    settings = get_settings()
    with pytest.raises(SafetyViolationError) as exc_info:
        validate_disposable_database_url(settings.DATABASE_URL)
    # Must reject either on disallowed cloud host (supabase) or protected DB name (postgres)
    err_str = str(exc_info.value)
    assert any(
        marker in err_str
        for marker in ("Disallowed target host detected", "protected/production name")
    )
