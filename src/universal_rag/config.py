"""Application configuration managed via Pydantic Settings.

Validates environment variables at startup and provides typed, immutable access
across the application layers.
"""

import re
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Core application settings with environment variable bindings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Application & Environment
    ENVIRONMENT: Literal["development", "testing", "production", "staging"] = "development"
    DEBUG: bool = False
    APP_NAME: str = "Universal RAG API"
    APP_VERSION: str = "0.1.0"
    API_V1_PREFIX: str = "/api/v1"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    ALLOWED_CORS_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:8000"]
    )

    # Security & Authentication
    SECRET_KEY: str = Field(
        default="development-insecure-secret-key-change-me-in-production-min32chars",
        description="Cryptographic secret key for signing JWTs and session tokens.",
    )
    ADMIN_API_KEY: str = Field(
        default="dev-admin-api-key-change-in-production",
        description="Administrative API key for managing Knowledge Bases and Datasets.",
    )
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # Administrative OTP Configuration
    OTP_CODE_LENGTH: int = 6
    OTP_EXPIRE_MINUTES: int = 10
    SMTP_HOST: str = "localhost"
    SMTP_PORT: int = 587
    SMTP_USER: str = "no-reply@example.com"
    SMTP_PASSWORD: str = ""
    SMTP_FROM_EMAIL: str = "no-reply@example.com"

    # PostgreSQL Database
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/universal_rag_db",
        description="Async PostgreSQL connection string.",
    )
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    DB_ECHO: bool = False
    DB_CONNECT_TIMEOUT_SECONDS: float = 3.0

    # Qdrant Vector Store (Qdrant Cloud baseline)
    QDRANT_URL: str = Field(
        default="http://localhost:6333",
        description="Qdrant cluster endpoint (e.g. Qdrant Cloud or local instance).",
    )
    QDRANT_API_KEY: str = Field(
        default="",
        description="API key for Qdrant Cloud authentication.",
    )
    QDRANT_COLLECTION_PREFIX: str = "rag"
    QDRANT_TIMEOUT_SECONDS: float = 5.0

    # Storage & Upload Limits
    STORAGE_BACKEND: Literal["local", "s3"] = "local"
    STORAGE_LOCAL_DIR: str = "./data/uploads"
    MAX_UPLOAD_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 MB
    ALLOWED_MIME_TYPES: list[str] = Field(
        default_factory=lambda: [
            "application/pdf",
            "text/plain",
            "text/markdown",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ]
    )

    # Local Embedding Model Configuration (No Cloud LLM / Hosted APIs)
    LOCAL_EMBEDDING_MODEL_ID: str = Field(
        default="Qwen/Qwen3-Embedding-0.6B",
        description="HuggingFace model identifier for local inference (e.g. Qwen/Qwen3-Embedding-0.6B).",
    )
    LOCAL_EMBEDDING_DEVICE: Literal["cpu", "cuda"] = "cpu"
    LOCAL_EMBEDDING_BATCH_SIZE: int = Field(default=32, ge=1, le=512)
    LOCAL_EMBEDDING_NORMALIZE: bool = True
    LOCAL_EMBEDDING_DIMENSION: int = Field(
        default=1024,
        description="Vector dimensionality produced by the local embedding model.",
    )
    LOCAL_EMBEDDING_QUERY_PREFIX: str = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
    LOCAL_EMBEDDING_CACHE_DIR: str | None = None

    # Chunking Defaults
    DEFAULT_CHUNK_SIZE: int = Field(default=500, ge=50, le=4000)
    DEFAULT_CHUNK_OVERLAP: int = Field(default=50, ge=0, le=1000)

    # Retrieval Defaults
    DEFAULT_RETRIEVAL_LIMIT: int = Field(default=10, ge=1, le=100)
    DEFAULT_SCORE_THRESHOLD: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("DEFAULT_SCORE_THRESHOLD", "LOCAL_EMBEDDING_CACHE_DIR", mode="before")
    @classmethod
    def empty_str_to_none(cls, value: Any) -> Any:
        """Coerce empty strings from environment files to None."""
        if value == "" or value is None:
            return None
        return value

    @field_validator("SECRET_KEY")
    @classmethod
    def validate_secret_key(cls, value: str) -> str:
        """Enforce strict secret key validation."""
        if len(value) < 16:
            raise ValueError("SECRET_KEY must be at least 16 characters long.")
        return value

    @field_validator("DEFAULT_CHUNK_OVERLAP")
    @classmethod
    def validate_overlap(cls, value: int, info: Any) -> int:
        """Ensure chunk overlap is strictly smaller than chunk size."""
        chunk_size = info.data.get("DEFAULT_CHUNK_SIZE", 500)
        if value >= chunk_size:
            raise ValueError("DEFAULT_CHUNK_OVERLAP must be strictly less than DEFAULT_CHUNK_SIZE.")
        return value

    @property
    def is_production(self) -> bool:
        """Helper to check if running in production."""
        return self.ENVIRONMENT == "production"

    @property
    def is_testing(self) -> bool:
        """Helper to check if running in test suite."""
        return self.ENVIRONMENT == "testing"

    def get_sanitized_dict(self) -> dict[str, Any]:
        """Return configuration dictionary with sensitive credentials masked."""
        data = self.model_dump()
        sensitive_keys = {
            "SECRET_KEY",
            "ADMIN_API_KEY",
            "QDRANT_API_KEY",
            "SMTP_PASSWORD",
        }
        for key in sensitive_keys:
            if key in data and data[key]:
                data[key] = "********"

        # Sanitize password in DATABASE_URL if present
        if "DATABASE_URL" in data and data["DATABASE_URL"]:
            data["DATABASE_URL"] = re.sub(
                r"://([^:]+):([^@]+)@",
                r"://\1:********@",
                str(data["DATABASE_URL"]),
            )
        return data


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()
