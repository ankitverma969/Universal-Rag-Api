"""Local embedding provider implementation and inference contracts."""

import asyncio
import logging
import math
from typing import Any

from universal_rag.core.errors import EmbeddingError
from universal_rag.services.embeddings.base import BaseLocalEmbeddingProvider

logger = logging.getLogger(__name__)


class LocalEmbeddingService(BaseLocalEmbeddingProvider):
    """Local embedding service providing document and query vector generation.

    Uses local host compute (CPU/CUDA) to encode text without external API calls.
    Adheres to model-specific asymmetric instructions (Qwen/BGE query prefixes).
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-Embedding-0.6B",
        dimension: int = 1024,
        device: str = "cpu",
        batch_size: int = 32,
        normalize: bool = True,
        query_prefix: str = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        cache_dir: str | None = None,
        mock_mode: bool = False,
        offline: bool = False,
    ) -> None:
        self._model_id = model_id
        self._dimension = dimension
        self._device = device
        self._batch_size = batch_size
        self._normalize = normalize
        self._query_prefix = query_prefix
        self._cache_dir = cache_dir
        self._mock_mode = mock_mode
        self._offline = offline
        self._model: Any = None
        self._is_loaded = False

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def query_prefix(self) -> str:
        return self._query_prefix

    @property
    def is_offline(self) -> bool:
        return self._offline

    def format_query(self, query: str) -> str:
        """Apply model-specific query instruction prefix if configured."""
        clean_query = query.strip()
        if self._query_prefix and not clean_query.startswith(self._query_prefix):
            return f"{self._query_prefix}{clean_query}"
        return clean_query

    def format_document(self, document_text: str) -> str:
        """Format document text for indexing (documents do not receive the query prefix)."""
        return document_text.strip()

    def validate_dimension(self, vector: list[float]) -> bool:
        """Check if vector matches the authoritative embedding dimension."""
        return len(vector) == self._dimension

    def validate_vector_values(self, vector: list[float]) -> bool:
        """Verify vector contains finite numeric values (no NaN or Inf)."""
        if len(vector) != self._dimension:
            return False
        return all(
            isinstance(x, (int, float)) and not math.isnan(x) and not math.isinf(x) for x in vector
        )

    def load_model(self) -> None:
        """Load local model into memory and warm up runtime."""
        if self._is_loaded:
            return

        if self._mock_mode:
            logger.info("Initializing LocalEmbeddingService in mock mode.")
            self._is_loaded = True
            return

        logger.info(
            "Initializing local embedding model '%s' on %s (dimension=%d, offline=%s)",
            self._model_id,
            self._device,
            self._dimension,
            self._offline,
        )
        try:
            # Check if transformers/torch is installed for live local inference
            try:
                import torch  # type: ignore[import-not-found]
                from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]

                kwargs: dict[str, Any] = {}
                if self._cache_dir:
                    kwargs["cache_dir"] = self._cache_dir
                if self._offline:
                    kwargs["local_files_only"] = True

                tokenizer = AutoTokenizer.from_pretrained(self._model_id, **kwargs)
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                model = AutoModel.from_pretrained(self._model_id, **kwargs).to(self._device)
                if hasattr(model, "config") and getattr(model.config, "pad_token_id", None) is None:
                    model.config.pad_token_id = tokenizer.pad_token_id
                model.eval()
                self._model = {"tokenizer": tokenizer, "model": model, "torch": torch}
            except (ImportError, Exception) as dep_err:
                if self._offline:
                    logger.error(
                        "Live PyTorch/Transformers not available or weights missing for '%s' (%s) in offline mode.",
                        self._model_id,
                        dep_err,
                    )
                    raise EmbeddingError(
                        f"Local embedding model '{self._model_id}' weights could not be loaded in offline mode: {dep_err}",
                        details={
                            "model_id": self._model_id,
                            "offline": self._offline,
                            "error": str(dep_err),
                        },
                    ) from dep_err
                logger.debug(
                    "Live PyTorch/Transformers not available for '%s' (%s). Operating in interface mode.",
                    self._model_id,
                    dep_err,
                )

            self._is_loaded = True
        except Exception as exc:
            if self._offline:
                logger.error("Failed to load local embedding model %s: %s", self._model_id, exc)
                raise EmbeddingError(
                    f"Failed to load local embedding model '{self._model_id}'",
                    details={"model_id": self._model_id, "device": self._device, "error": str(exc)},
                ) from exc
            self._is_loaded = True

    def unload_model(self) -> None:
        """Release loaded model weights from memory."""
        self._model = None
        self._is_loaded = False
        logger.info("Unloaded local embedding model '%s'", self._model_id)

    def _infer_pytorch_sync(self, prepared_docs: list[str]) -> list[list[float]]:
        """Synchronous PyTorch inference helper intended to run in a worker thread."""
        tokenizer = self._model["tokenizer"]
        model = self._model["model"]
        torch = self._model["torch"]

        all_embeddings: list[list[float]] = []
        for i in range(0, len(prepared_docs), self._batch_size):
            batch = prepared_docs[i : i + self._batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=8192,
                return_tensors="pt",
            ).to(self._device)

            with torch.no_grad():
                outputs = model(**inputs)
                # Mean pooling over attention mask
                last_hidden = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"].unsqueeze(-1)
                embeddings = (last_hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
                if self._normalize:
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                all_embeddings.extend(embeddings.cpu().tolist())

        return all_embeddings

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Generate vector embeddings for document chunks in bounded batches."""
        if not self._is_loaded:
            self.load_model()

        if not documents:
            return []

        prepared_docs = [self.format_document(doc) for doc in documents]
        if any(not doc for doc in prepared_docs):
            raise EmbeddingError("Cannot generate embeddings for empty document chunks.")

        # If live PyTorch/Transformers model is available:
        if self._model and isinstance(self._model, dict) and "model" in self._model:
            try:
                return await asyncio.to_thread(self._infer_pytorch_sync, prepared_docs)
            except Exception as exc:
                logger.error("Live local embedding inference error: %s", exc)
                raise EmbeddingError(
                    f"Local embedding inference failed for model '{self._model_id}': {exc}",
                    details={"model_id": self._model_id, "error": str(exc)},
                ) from exc

        # In test / mock mode, generate deterministic 1024-dim normalized pseudo-vectors
        if self._mock_mode:
            results: list[list[float]] = []
            for doc in prepared_docs:
                # Deterministic pseudo-random vector derived from text hash
                import hashlib

                h = int(hashlib.md5(doc.encode("utf-8")).hexdigest(), 16)
                vec = [(float((h + i * 31) % 1000) / 1000.0) - 0.5 for i in range(self._dimension)]
                # Normalize
                norm = math.sqrt(sum(x * x for x in vec)) or 1.0
                results.append([x / norm for x in vec])
            return results

        # If model weights are not loaded and mock mode is False
        raise EmbeddingError(
            f"Local embedding model '{self._model_id}' weights are not available in memory. "
            "Install PyTorch and download model weights, or set mock_mode=True for testing.",
            details={"model_id": self._model_id, "dimension": self._dimension},
        )

    async def embed_query(self, query: str) -> list[float]:
        """Generate vector embedding for a single query using asymmetric prefix."""
        if not self._is_loaded:
            self.load_model()

        clean_query = query.strip()
        if not clean_query:
            raise EmbeddingError("Cannot generate embedding for an empty search query.")

        formatted_query = self.format_query(clean_query)
        res = await self.embed_documents([formatted_query])
        if not res:
            raise EmbeddingError("Failed generating query embedding.")
        vec = res[0]
        if not self.validate_dimension(vec):
            raise EmbeddingError(
                f"Query vector dimension mismatch: expected {self._dimension}, received {len(vec)}",
                details={"expected": self._dimension, "received": len(vec)},
            )
        if not self.validate_vector_values(vec):
            raise EmbeddingError("Query vector contains NaN or infinite values.")
        return vec
