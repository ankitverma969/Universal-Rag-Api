"""Authoritative registry for supported local embedding models and their dimensions."""

from dataclasses import dataclass

from universal_rag.core.errors import ConflictError, ValidationError


@dataclass(frozen=True)
class EmbeddingModelMetadata:
    """Immutable specifications for a supported local embedding model."""

    model_id: str
    dimension: int
    max_sequence_length: int
    supports_multilingual: bool
    normalize: bool
    query_prefix: str
    description: str


# Authoritative registry of validated local embedding models
SUPPORTED_EMBEDDING_MODELS: dict[str, EmbeddingModelMetadata] = {
    "Qwen/Qwen3-Embedding-0.6B": EmbeddingModelMetadata(
        model_id="Qwen/Qwen3-Embedding-0.6B",
        dimension=1024,
        max_sequence_length=8192,
        supports_multilingual=True,
        normalize=True,
        query_prefix="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        description="High-performance multilingual local embedding model supporting English, Hindi, Hinglish, and cross-lingual retrieval.",
    ),
}

DEFAULT_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"


def get_model_metadata(model_id: str) -> EmbeddingModelMetadata:
    """Retrieve and validate embedding model metadata from authoritative registry."""
    if model_id not in SUPPORTED_EMBEDDING_MODELS:
        supported = list(SUPPORTED_EMBEDDING_MODELS.keys())
        raise ValidationError(
            f"Unsupported embedding model '{model_id}'. Supported models are: {supported}",
            details={"model_id": model_id, "supported_models": supported},
        )
    return SUPPORTED_EMBEDDING_MODELS[model_id]


def validate_embedding_config(
    model_id: str, dimension: int | None = None
) -> EmbeddingModelMetadata:
    """Verify that the requested embedding model and dimension are compatible."""
    meta = get_model_metadata(model_id)
    if dimension is not None and dimension != meta.dimension:
        raise ConflictError(
            f"Dimension mismatch for model '{model_id}': declared dimension is {meta.dimension}, but requested {dimension}.",
            details={
                "model_id": model_id,
                "expected_dimension": meta.dimension,
                "requested_dimension": dimension,
            },
        )
    return meta


class EmbeddingRegistry:
    """Registry interface for model specification lookups."""

    @staticmethod
    def get_model_spec(model_id: str) -> EmbeddingModelMetadata | None:
        """Get model metadata or None if unsupported."""
        return SUPPORTED_EMBEDDING_MODELS.get(model_id)

    @staticmethod
    def list_supported_models() -> list[str]:
        """List all supported model identifiers."""
        return list(SUPPORTED_EMBEDDING_MODELS.keys())


EMBEDDING_REGISTRY = EmbeddingRegistry()
