"""Qdrant Cloud vector store implementation."""

import asyncio
import logging
import re
import time
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from universal_rag.core.errors import ConflictError, VectorStoreError
from universal_rag.vectorstore.base import BaseVectorStore, VectorPoint, VectorSearchResult

logger = logging.getLogger(__name__)


def sanitize_qdrant_error(error_str: str) -> str:
    """Strip API keys or credential tokens from error messages."""
    return re.sub(r"(api[_-]?key=)[^& \'\"]+", r"\1********", error_str, flags=re.IGNORECASE)


class QdrantVectorStore(BaseVectorStore):
    """Qdrant client implementation supporting Qdrant Cloud and local instances."""

    def __init__(
        self,
        url: str,
        api_key: str | None = None,
        timeout: float = 5.0,
        client: AsyncQdrantClient | None = None,
    ) -> None:
        self.url = url
        self.api_key = api_key if api_key else None
        self.timeout = timeout
        self._client: AsyncQdrantClient | None = client

    @property
    def client(self) -> AsyncQdrantClient:
        """Lazily initialize the AsyncQdrantClient if not injected."""
        if self._client is None:
            self._client = AsyncQdrantClient(
                url=self.url,
                api_key=self.api_key,
                timeout=int(self.timeout),
            )
        return self._client

    async def close(self) -> None:
        """Cleanly close connection pool on application shutdown."""
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def collection_exists(self, collection_name: str) -> bool:
        """Check if collection exists in Qdrant."""
        try:
            return bool(await self.client.collection_exists(collection_name))
        except Exception as exc:
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.error(
                "Failed checking existence of collection %s: %s", collection_name, safe_msg
            )
            raise VectorStoreError(
                f"Could not verify collection '{collection_name}'", {"details": safe_msg}
            ) from exc

    async def get_collection_dimension(self, collection_name: str) -> int | None:
        """Inspect the vector dimension of an existing Qdrant collection."""
        try:
            exists = await self.client.collection_exists(collection_name)
            if not exists:
                return None
            info = await self.client.get_collection(collection_name)
            if info.config and info.config.params:
                vectors = info.config.params.vectors
                size = getattr(vectors, "size", None)
                if size is not None:
                    return int(size)
                if isinstance(vectors, dict) and "" in vectors:
                    v_size = getattr(vectors[""], "size", None)
                    if v_size is not None:
                        return int(v_size)
            return None
        except Exception as exc:
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.error(
                "Failed inspecting dimension of collection %s: %s", collection_name, safe_msg
            )
            raise VectorStoreError(
                f"Could not inspect collection '{collection_name}'", {"details": safe_msg}
            ) from exc

    async def ensure_collection(
        self, collection_name: str, dimension: int, distance: str = "Cosine"
    ) -> None:
        """Ensure collection exists in Qdrant with matching vector dimensions (idempotent)."""
        dist = (
            qmodels.Distance[distance.upper()]
            if hasattr(qmodels.Distance, distance.upper())
            else qmodels.Distance.COSINE
        )
        try:
            exists = await self.client.collection_exists(collection_name)
            if not exists:
                await self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=qmodels.VectorParams(size=dimension, distance=dist),
                )
            else:
                # Verify existing collection compatibility
                existing_dim = await self.get_collection_dimension(collection_name)
                if existing_dim is not None and existing_dim != dimension:
                    raise ConflictError(
                        f"Existing Qdrant collection '{collection_name}' has vector dimension {existing_dim}, "
                        f"which is incompatible with required dimension {dimension}.",
                        details={
                            "collection_name": collection_name,
                            "existing_dimension": existing_dim,
                            "required_dimension": dimension,
                        },
                    )

            # Ensure payload indexes for filtering, deletion, and sparse search (idempotent)
            for field in ("document_id", "dataset_id"):
                try:
                    await self.client.create_payload_index(
                        collection_name=collection_name,
                        field_name=field,
                        field_schema=qmodels.PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    pass

            try:
                await self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name="version",
                    field_schema=qmodels.PayloadSchemaType.INTEGER,
                )
            except Exception:
                pass

            try:
                await self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name="content",
                    field_schema=qmodels.TextIndexParams(
                        type=qmodels.TextIndexType.TEXT,
                        tokenizer=qmodels.TokenizerType.MULTILINGUAL,
                        lowercase=True,
                    ),
                )
            except Exception:
                pass

        except ConflictError:
            raise
        except Exception as exc:
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.error("Failed to ensure Qdrant collection %s: %s", collection_name, safe_msg)
            raise VectorStoreError(
                f"Could not initialize collection '{collection_name}'", {"details": safe_msg}
            ) from exc

    async def delete_collection(self, collection_name: str) -> bool:
        """Delete an entire vector collection in Qdrant."""
        try:
            exists = await self.client.collection_exists(collection_name)
            if not exists:
                return False
            return bool(await self.client.delete_collection(collection_name))
        except Exception as exc:
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.error("Failed to delete Qdrant collection %s: %s", collection_name, safe_msg)
            raise VectorStoreError(
                f"Failed to delete collection '{collection_name}'", {"details": safe_msg}
            ) from exc

    async def upsert(self, collection_name: str, points: list[VectorPoint]) -> None:
        """Upsert points into Qdrant collection with structured payload."""
        try:
            q_points = [
                qmodels.PointStruct(
                    id=p.id,
                    vector=p.vector,
                    payload=p.to_payload(),
                )
                for p in points
            ]
            await self.client.upsert(
                collection_name=collection_name,
                points=q_points,
                wait=True,
            )
        except Exception as exc:
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.error("Failed upserting vectors into %s: %s", collection_name, safe_msg)
            raise VectorStoreError(
                f"Upsert failed for collection '{collection_name}'", {"details": safe_msg}
            ) from exc

    async def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 10,
        dataset_ids: list[str] | None = None,
        score_threshold: float | None = None,
        filter_criteria: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """Perform similarity search with optional dataset and payload filtering."""
        try:
            must_conditions: list[qmodels.Condition] = []

            # Filter by datasets if specified
            if dataset_ids:
                must_conditions.append(
                    qmodels.FieldCondition(
                        key="dataset_id",
                        match=qmodels.MatchAny(any=dataset_ids),
                    )
                )

            # Additional key-value filters
            if filter_criteria:
                for k, v in filter_criteria.items():
                    must_conditions.append(
                        qmodels.FieldCondition(
                            key=f"metadata.{k}",
                            match=qmodels.MatchValue(value=v),
                        )
                    )

            query_filter = qmodels.Filter(must=must_conditions) if must_conditions else None

            results = await self.client.query_points(
                collection_name=collection_name,
                query=query_vector,
                limit=limit,
                query_filter=query_filter,
                score_threshold=score_threshold,
                with_payload=True,
            )

            formatted_results: list[VectorSearchResult] = []
            for r in results.points:
                payload = dict(r.payload or {})
                formatted_results.append(
                    VectorSearchResult(
                        id=str(r.id),
                        score=float(r.score),
                        knowledge_base_id=str(payload.get("knowledge_base_id", "")),
                        dataset_id=str(payload.get("dataset_id", "")),
                        document_id=str(payload.get("document_id", "")),
                        chunk_index=int(payload.get("chunk_index", 0)),
                        content=str(payload.get("content", "")),
                        version=int(payload.get("version", 1)),
                        metadata=dict(payload.get("metadata", {})),
                    )
                )
            return formatted_results
        except Exception as exc:
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.error("Failed querying vectors from %s: %s", collection_name, safe_msg)
            raise VectorStoreError(
                f"Search failed for collection '{collection_name}'", {"details": safe_msg}
            ) from exc

    async def sparse_search(
        self,
        collection_name: str,
        query_text: str,
        limit: int = 10,
        dataset_ids: list[str] | None = None,
        filter_criteria: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """Perform lexical keyword search on document chunks in Qdrant with BM25 scoring."""
        try:
            must_conditions: list[qmodels.Condition] = []

            # Filter by datasets if specified
            if dataset_ids:
                must_conditions.append(
                    qmodels.FieldCondition(
                        key="dataset_id",
                        match=qmodels.MatchAny(any=dataset_ids),
                    )
                )

            # Additional key-value filters
            if filter_criteria:
                for k, v in filter_criteria.items():
                    must_conditions.append(
                        qmodels.FieldCondition(
                            key=f"metadata.{k}",
                            match=qmodels.MatchValue(value=v),
                        )
                    )

            query_filter = qmodels.Filter(must=must_conditions) if must_conditions else None

            # 1. Primary path: MatchText filter for independent collection-wide sparse discovery
            text_conditions = list(must_conditions)
            text_conditions.append(
                qmodels.FieldCondition(
                    key="content",
                    match=qmodels.MatchText(text=query_text),
                )
            )
            text_filter = qmodels.Filter(must=text_conditions)

            points_res: list[Any] = []
            scroll_limit = max(limit * 3, 50)
            try:
                scroll_res, _ = await self.client.scroll(
                    collection_name=collection_name,
                    scroll_filter=text_filter,
                    limit=scroll_limit,
                    with_payload=True,
                    with_vectors=False,
                )
                points_res = list(scroll_res)
            except Exception as exc:
                logger.debug(
                    "MatchText text filter query failed; falling back to base filter scroll: %s",
                    exc,
                )

            # 2. Fallback path if MatchText returns 0 or fails (e.g. index missing or mock client in tests)
            if not points_res:
                scroll_res, _ = await self.client.scroll(
                    collection_name=collection_name,
                    scroll_filter=query_filter,
                    limit=scroll_limit,
                    with_payload=True,
                    with_vectors=False,
                )
                points_res = list(scroll_res)

            if not points_res:
                return []

            from universal_rag.services.retrieval.hybrid import BM25Scorer

            candidates: list[VectorSearchResult] = []
            contents: list[str] = []
            for r in points_res:
                payload = dict(r.payload or {})
                chunk_content = str(payload.get("content", ""))
                contents.append(chunk_content)
                candidates.append(
                    VectorSearchResult(
                        id=str(r.id),
                        score=0.0,
                        knowledge_base_id=str(payload.get("knowledge_base_id", "")),
                        dataset_id=str(payload.get("dataset_id", "")),
                        document_id=str(payload.get("document_id", "")),
                        chunk_index=int(payload.get("chunk_index", 0)),
                        content=chunk_content,
                        version=int(payload.get("version", 1)),
                        metadata=dict(payload.get("metadata", {})),
                    )
                )

            scorer = BM25Scorer()
            scores = scorer.score_documents(query_text, contents)

            for cand, s in zip(candidates, scores, strict=True):
                cand.score = s

            # Filter out chunks with 0 lexical relevance and sort descending by BM25 score
            relevant = [c for c in candidates if c.score > 0.0]
            relevant.sort(key=lambda c: c.score, reverse=True)
            return relevant[:limit]
        except Exception as exc:
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.error("Failed sparse search from %s: %s", collection_name, safe_msg)
            raise VectorStoreError(
                f"Sparse search failed for collection '{collection_name}'", {"details": safe_msg}
            ) from exc

    async def delete_by_document_id(self, collection_name: str, document_id: str) -> None:
        """Delete all points associated with a document_id payload filter."""
        try:
            doc_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="document_id",
                        match=qmodels.MatchValue(value=document_id),
                    )
                ]
            )
            await self.client.delete(
                collection_name=collection_name,
                points_selector=doc_filter,
                wait=True,
            )
        except Exception as exc:
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.error("Failed deleting document %s vectors: %s", document_id, safe_msg)
            raise VectorStoreError(
                f"Delete failed for document '{document_id}'", {"details": safe_msg}
            ) from exc

    async def delete_by_document_version(
        self,
        collection_name: str,
        document_id: str,
        version: int | None = None,
        older_than_version: int | None = None,
    ) -> None:
        """Delete points for a document matching a specific version or older versions."""
        try:
            must_conditions: list[qmodels.Condition] = [
                qmodels.FieldCondition(
                    key="document_id",
                    match=qmodels.MatchValue(value=document_id),
                )
            ]
            if version is not None:
                if version == 1:
                    must_conditions.append(
                        qmodels.Filter(
                            should=[
                                qmodels.FieldCondition(
                                    key="version", match=qmodels.MatchValue(value=1)
                                ),
                                qmodels.IsEmptyCondition(
                                    is_empty=qmodels.PayloadField(key="version")
                                ),
                            ]
                        )
                    )
                else:
                    must_conditions.append(
                        qmodels.FieldCondition(
                            key="version",
                            match=qmodels.MatchValue(value=version),
                        )
                    )
            if older_than_version is not None:
                must_conditions.append(
                    qmodels.Filter(
                        should=[
                            qmodels.FieldCondition(
                                key="version",
                                range=qmodels.Range(lt=older_than_version),
                            ),
                            qmodels.IsEmptyCondition(is_empty=qmodels.PayloadField(key="version")),
                        ]
                    )
                )

            doc_filter = qmodels.Filter(must=must_conditions)
            await self.client.delete(
                collection_name=collection_name,
                points_selector=doc_filter,
                wait=True,
            )
        except Exception as exc:
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.error(
                "Failed deleting document %s vectors by version: %s", document_id, safe_msg
            )
            raise VectorStoreError(
                f"Delete failed for document '{document_id}' by version", {"details": safe_msg}
            ) from exc

    async def delete_by_dataset_id(self, collection_name: str, dataset_id: str) -> None:
        """Delete all points associated with a dataset_id payload filter."""
        try:
            dataset_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="dataset_id",
                        match=qmodels.MatchValue(value=dataset_id),
                    )
                ]
            )
            await self.client.delete(
                collection_name=collection_name,
                points_selector=dataset_filter,
                wait=True,
            )
        except Exception as exc:
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.error("Failed deleting dataset %s vectors: %s", dataset_id, safe_msg)
            raise VectorStoreError(
                f"Delete failed for dataset '{dataset_id}'", {"details": safe_msg}
            ) from exc

    async def health_check(self, timeout: float = 3.0) -> tuple[bool, float, str | None]:
        """Check Qdrant health and connectivity with bounded timeout."""
        start_time = time.perf_counter()
        try:
            await asyncio.wait_for(self.client.get_collections(), timeout=timeout)
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return True, round(latency_ms, 2), None
        except TimeoutError:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            logger.warning("Qdrant health check timed out after %.2fs", timeout)
            return False, round(latency_ms, 2), f"Qdrant connection timed out after {timeout}s"
        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            safe_msg = sanitize_qdrant_error(str(exc))
            logger.warning("Qdrant health check failed: %s", safe_msg)
            return False, round(latency_ms, 2), safe_msg
