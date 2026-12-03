"""Regression test suite for Category A: Configuration, Startup, and Settings Validation."""

import pytest
from pydantic import ValidationError

from universal_rag.config import Settings


def test_config_documented_defaults() -> None:
    """Verify standard default configuration parameters when no .env is loaded."""
    cfg = Settings(_env_file=None, SECRET_KEY="a" * 32)
    assert cfg.APP_NAME == "Universal RAG API"
    assert cfg.LOCAL_EMBEDDING_MODEL_ID == "Qwen/Qwen3-Embedding-0.6B"
    assert cfg.LOCAL_EMBEDDING_DIMENSION == 1024
    assert cfg.DEFAULT_CHUNK_SIZE == 500
    assert cfg.DEFAULT_CHUNK_OVERLAP == 50
    assert cfg.DEFAULT_RETRIEVAL_LIMIT == 5
    assert cfg.MAX_RETRIEVAL_LIMIT == 100
    assert cfg.MAX_CONTEXT_TOKENS == 4096
    assert cfg.JOB_LEASE_SECONDS == 300
    assert cfg.MAX_JOB_RETRIES == 3


def test_config_env_file_override_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that environment variables take precedence over defaults."""
    monkeypatch.setenv("DEFAULT_RETRIEVAL_LIMIT", "25")
    cfg = Settings(SECRET_KEY="a" * 32)
    assert cfg.DEFAULT_RETRIEVAL_LIMIT == 25


def test_config_chunk_overlap_validation() -> None:
    """Verify that chunk overlap cannot be greater than or equal to chunk size."""
    # Boundary: overlap == size
    with pytest.raises(
        ValidationError, match="DEFAULT_CHUNK_OVERLAP must be strictly less than DEFAULT_CHUNK_SIZE"
    ):
        Settings(SECRET_KEY="a" * 32, DEFAULT_CHUNK_SIZE=200, DEFAULT_CHUNK_OVERLAP=200)

    # Overlap > size
    with pytest.raises(
        ValidationError, match="DEFAULT_CHUNK_OVERLAP must be strictly less than DEFAULT_CHUNK_SIZE"
    ):
        Settings(SECRET_KEY="a" * 32, DEFAULT_CHUNK_SIZE=200, DEFAULT_CHUNK_OVERLAP=250)

    # Valid: overlap < size
    valid_cfg = Settings(SECRET_KEY="a" * 32, DEFAULT_CHUNK_SIZE=200, DEFAULT_CHUNK_OVERLAP=199)
    assert valid_cfg.DEFAULT_CHUNK_OVERLAP == 199


def test_config_secret_key_length_enforcement() -> None:
    """Verify that secret keys shorter than 16 characters are rejected."""
    with pytest.raises(ValidationError, match="SECRET_KEY must be at least 16 characters long"):
        Settings(SECRET_KEY="too-short")

    valid_cfg = Settings(SECRET_KEY="valid-secret-key-16-chars")
    assert valid_cfg.SECRET_KEY == "valid-secret-key-16-chars"


def test_config_invalid_enums_rejected() -> None:
    """Verify that unsupported enum values for environments, devices, and search modes are rejected."""
    with pytest.raises(ValidationError):
        Settings(SECRET_KEY="a" * 32, ENVIRONMENT="nonexistent_env")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Settings(SECRET_KEY="a" * 32, LOCAL_EMBEDDING_DEVICE="tpu")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Settings(SECRET_KEY="a" * 32, DEFAULT_SEARCH_MODE="random_search")  # type: ignore[arg-type]


def test_config_bounds_on_numeric_settings() -> None:
    """Verify bounds (ge, le) on numeric limits."""
    # Chunk size too small (<50)
    with pytest.raises(ValidationError):
        Settings(SECRET_KEY="a" * 32, DEFAULT_CHUNK_SIZE=49)

    # Negative overlap (<0)
    with pytest.raises(ValidationError):
        Settings(SECRET_KEY="a" * 32, DEFAULT_CHUNK_OVERLAP=-1)

    # Batch size too large (>512)
    with pytest.raises(ValidationError):
        Settings(SECRET_KEY="a" * 32, LOCAL_EMBEDDING_BATCH_SIZE=1000)

    # Context tokens too small (<128)
    with pytest.raises(ValidationError):
        Settings(SECRET_KEY="a" * 32, MAX_CONTEXT_TOKENS=64)


def test_config_empty_strings_coerced_to_none() -> None:
    """Verify that empty string values for optional fields are coerced to None."""
    cfg = Settings(
        SECRET_KEY="a" * 32,
        DEFAULT_SCORE_THRESHOLD="",  # type: ignore[arg-type]
        LOCAL_EMBEDDING_CACHE_DIR="",
    )
    assert cfg.DEFAULT_SCORE_THRESHOLD is None
    assert cfg.LOCAL_EMBEDDING_CACHE_DIR is None


def test_config_credential_sanitization() -> None:
    """Verify that get_sanitized_dict securely masks all secret values and URLs."""
    cfg = Settings(
        SECRET_KEY="super-secret-cryptographic-key-32b",
        ADMIN_API_KEY="admin-secret-token",
        QDRANT_API_KEY="qdrant-secret-key",
        SMTP_PASSWORD="smtp-secret-password",
        DATABASE_URL="postgresql+asyncpg://myuser:mypassword@db.example.com:5432/ragdb",
    )
    sanitized = cfg.get_sanitized_dict()

    assert sanitized["SECRET_KEY"] == "********"
    assert sanitized["ADMIN_API_KEY"] == "********"
    assert sanitized["QDRANT_API_KEY"] == "********"
    assert sanitized["SMTP_PASSWORD"] == "********"
    assert "mypassword" not in sanitized["DATABASE_URL"]
    assert (
        "postgresql+asyncpg://myuser:********@db.example.com:5432/ragdb"
        == sanitized["DATABASE_URL"]
    )


def test_config_environment_helper_properties() -> None:
    """Verify is_production and is_testing helpers."""
    prod_cfg = Settings(SECRET_KEY="a" * 32, ENVIRONMENT="production")
    assert prod_cfg.is_production is True
    assert prod_cfg.is_testing is False

    test_cfg = Settings(SECRET_KEY="a" * 32, ENVIRONMENT="testing")
    assert test_cfg.is_production is False
    assert test_cfg.is_testing is True
