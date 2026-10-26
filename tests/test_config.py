"""Tests for configuration settings, validation, and secret sanitization."""

import pytest
from pydantic import ValidationError

from universal_rag.config import Settings


def test_settings_default_values() -> None:
    """Verify default configuration values instantiate correctly."""
    settings = Settings()
    assert settings.APP_NAME == "Universal RAG API"
    assert settings.API_V1_PREFIX == "/api/v1"
    assert settings.PORT == 8000
    assert not settings.is_production
    assert settings.LOCAL_EMBEDDING_MODEL_ID == "Qwen/Qwen3-Embedding-0.6B"
    assert settings.LOCAL_EMBEDDING_DIMENSION == 1024
    assert settings.DEFAULT_CHUNK_SIZE == 500
    assert settings.DEFAULT_CHUNK_OVERLAP == 50
    assert settings.DEFAULT_RETRIEVAL_LIMIT == 10


def test_settings_secret_key_validation() -> None:
    """Ensure weak secret keys (< 16 chars) trigger validation failure."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(SECRET_KEY="too-short")
    assert "SECRET_KEY must be at least 16 characters long" in str(exc_info.value)


def test_settings_overlap_validation() -> None:
    """Ensure chunk overlap cannot be greater than or equal to chunk size."""
    with pytest.raises(ValidationError):
        Settings(DEFAULT_CHUNK_SIZE=200, DEFAULT_CHUNK_OVERLAP=200)

    with pytest.raises(ValidationError):
        Settings(DEFAULT_CHUNK_SIZE=200, DEFAULT_CHUNK_OVERLAP=250)

    valid = Settings(DEFAULT_CHUNK_SIZE=200, DEFAULT_CHUNK_OVERLAP=50)
    assert valid.DEFAULT_CHUNK_OVERLAP == 50


def test_settings_sanitized_dict_masks_secrets() -> None:
    """Ensure get_sanitized_dict strips passwords, API keys, and secret keys."""
    settings = Settings(
        SECRET_KEY="super-secret-key-that-is-at-least-32-chars-long",
        QDRANT_API_KEY="th1s-1s-4-s3cr3t-k3y",
        DATABASE_URL="postgresql+asyncpg://admin_user:MySecretPassword123@db.example.com:5432/mydb",
    )
    sanitized = settings.get_sanitized_dict()

    assert sanitized["SECRET_KEY"] == "********"
    assert sanitized["QDRANT_API_KEY"] == "********"
    assert "MySecretPassword123" not in sanitized["DATABASE_URL"]
    assert "admin_user:********@db.example.com" in sanitized["DATABASE_URL"]


def test_settings_environment_properties() -> None:
    """Verify environment detection properties."""
    dev_settings = Settings(ENVIRONMENT="development")
    assert not dev_settings.is_production
    assert not dev_settings.is_testing

    prod_settings = Settings(ENVIRONMENT="production")
    assert prod_settings.is_production
    assert not prod_settings.is_testing

    test_settings = Settings(ENVIRONMENT="testing")
    assert not test_settings.is_production
    assert test_settings.is_testing
