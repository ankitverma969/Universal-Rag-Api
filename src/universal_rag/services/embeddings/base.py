"""Local embedding provider interface and contract."""

from abc import ABC, abstractmethod


class BaseLocalEmbeddingProvider(ABC):
    """Abstract interface for local dense embedding inference.

    All embedding operations execute locally on the host machine (CPU/GPU)
    without calling external or cloud-hosted embedding APIs.
    """

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Return the HuggingFace or ONNX model identifier."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the vector dimensionality produced by the local model."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Check whether the model weights are loaded into memory/device."""

    @abstractmethod
    def load_model(self) -> None:
        """Load and warm up model weights into memory/device for reuse across requests."""

    @abstractmethod
    def unload_model(self) -> None:
        """Release model weights and clear GPU/CPU memory."""

    @abstractmethod
    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Generate dense vector embeddings for document chunks during ingestion."""

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        """Generate a dense vector embedding for a raw search query at request time.

        Applies asymmetric query instructions or prefixes if required by the model.
        """

    def validate_dimension(self, vector: list[float]) -> bool:
        """Validate that a generated vector matches the declared model dimensionality."""
        return len(vector) == self.dimension
