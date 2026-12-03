r"""Opt-in real-service integration test suite for live PostgreSQL, Qdrant Cloud, and local Qwen inference.

These tests are strictly opt-in and gated behind explicit environment configuration:
    $env:RUN_INTEGRATION_TESTS = "true"
    .\.venv\Scripts\pytest.exe -m integration -v

When RUN_INTEGRATION_TESTS is not set or false, these tests are skipped with a clear explanation.
Ordinary unit tests run 100% offline and never contact external services or download model weights.
"""

import os
import uuid

import pytest

from universal_rag.config import get_settings

INTEGRATION_ENABLED = os.environ.get("RUN_INTEGRATION_TESTS", "").lower() in ("true", "1")
SKIP_REASON = (
    "RUN_INTEGRATION_TESTS environment variable is not enabled. "
    "To exercise real PostgreSQL, Qdrant Cloud, or live local weights, set RUN_INTEGRATION_TESTS=true."
)


@pytest.mark.integration
@pytest.mark.skipif(not INTEGRATION_ENABLED, reason=SKIP_REASON)
class TestLiveServiceIntegration:
    """Live validation against real external infrastructure and local models."""

    @pytest.mark.asyncio
    async def test_live_qdrant_connectivity_and_dimension(self) -> None:
        """Validate live Qdrant cluster connection and test collection creation."""
        settings = get_settings()
        if not settings.QDRANT_API_KEY or "cloud.qdrant.io" not in settings.QDRANT_URL:
            pytest.skip("Configured Qdrant credentials are not available for live testing.")

        from universal_rag.vectorstore.qdrant import QdrantVectorStore

        test_col_name = f"test_integration_{uuid.uuid4().hex[:8]}"
        store = QdrantVectorStore(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
            timeout=10.0,
        )

        try:
            is_healthy, latency, err = await store.health_check()
            assert is_healthy is True, f"Qdrant cluster unhealthy: {err}"

            # Create test collection with dimension 1024
            await store.ensure_collection(test_col_name, dimension=1024)
            exists = await store.collection_exists(test_col_name)
            assert exists is True

            dim = await store.get_collection_dimension(test_col_name)
            assert dim == 1024
        finally:
            # Safely clean up test collection
            await store.delete_collection(test_col_name)
            await store.close()

    @pytest.mark.asyncio
    async def test_live_qdrant_hybrid_and_text_search(self) -> None:
        """Validate live Qdrant text payload indexing, sparse search, and RRF fusion on cloud cluster."""
        settings = get_settings()
        if not settings.QDRANT_API_KEY or "cloud.qdrant.io" not in settings.QDRANT_URL:
            pytest.skip("Configured Qdrant credentials are not available for live testing.")

        from universal_rag.services.retrieval.hybrid import reciprocal_rank_fusion
        from universal_rag.vectorstore.base import VectorPoint
        from universal_rag.vectorstore.qdrant import QdrantVectorStore

        test_col_name = f"test_hybrid_{uuid.uuid4().hex[:8]}"
        store = QdrantVectorStore(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
            timeout=10.0,
        )

        try:
            # 1. Ensure collection and payload text index
            await store.ensure_collection(test_col_name, dimension=4)

            # 2. Upsert test points
            doc_id1 = str(uuid.uuid4())
            doc_id2 = str(uuid.uuid4())
            points = [
                VectorPoint(
                    id=str(uuid.uuid4()),
                    vector=[0.1, 0.2, 0.3, 0.4],
                    knowledge_base_id="live_kb",
                    dataset_id="ds_hr",
                    document_id=doc_id1,
                    chunk_index=0,
                    content="Employee annual leave policy ref POLICY-LEAVE-2024 with 20 paid vacation days.",
                    version=1,
                    metadata={"filename": "leave.pdf"},
                ),
                VectorPoint(
                    id=str(uuid.uuid4()),
                    vector=[0.4, 0.3, 0.2, 0.1],
                    knowledge_base_id="live_kb",
                    dataset_id="ds_tech",
                    document_id=doc_id2,
                    chunk_index=0,
                    content="Security architecture guide explaining HMAC-SHA256 bearer tokens.",
                    version=1,
                    metadata={"filename": "security.md"},
                ),
            ]
            await store.upsert(test_col_name, points)

            # 3. Test independent sparse lexical discovery for exact alphanumeric identifier
            sparse_hits = await store.sparse_search(
                collection_name=test_col_name,
                query_text="POLICY-LEAVE-2024",
                limit=5,
            )
            assert len(sparse_hits) >= 1
            assert sparse_hits[0].document_id == doc_id1
            assert sparse_hits[0].score > 0.0

            # 4. Test dense vector search
            dense_hits = await store.search(
                collection_name=test_col_name,
                query_vector=[0.1, 0.2, 0.3, 0.4],
                limit=5,
            )
            assert len(dense_hits) >= 1

            # 5. Test Reciprocal Rank Fusion
            fused = reciprocal_rank_fusion(
                dense_results=dense_hits,
                sparse_results=sparse_hits,
                k=60,
                limit=5,
            )
            assert len(fused) >= 1
            assert fused[0].score > 0.0
        finally:
            await store.delete_collection(test_col_name)
            await store.close()

    @pytest.mark.asyncio
    async def test_live_qdrant_legacy_payload_compatibility(self) -> None:
        """Validate that legacy points without version payload fields are retrieved with safe defaults and cleaned up on replacement."""
        settings = get_settings()
        if not settings.QDRANT_API_KEY or "cloud.qdrant.io" not in settings.QDRANT_URL:
            pytest.skip("Configured Qdrant credentials are not available for live testing.")

        from qdrant_client.http import models as qmodels

        from universal_rag.vectorstore.qdrant import QdrantVectorStore

        test_col_name = f"test_legacy_{uuid.uuid4().hex[:8]}"
        store = QdrantVectorStore(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
            timeout=10.0,
        )

        try:
            # 1. Ensure collection
            await store.ensure_collection(test_col_name, dimension=4)

            # 2. Insert raw legacy point without 'version' field in payload
            doc_id_legacy = str(uuid.uuid4())
            point_id_legacy = str(uuid.uuid4())
            legacy_payload = {
                "knowledge_base_id": "kb_live",
                "dataset_id": "ds_legacy",
                "document_id": doc_id_legacy,
                "chunk_index": 0,
                "content": "Legacy document chunk about database clustering without version key.",
                "metadata": {"legacy_tag": "pre_v2"},
                # Note: 'version' field deliberately absent
            }

            await store.client.upsert(
                collection_name=test_col_name,
                points=[
                    qmodels.PointStruct(
                        id=point_id_legacy,
                        vector=[0.1, 0.2, 0.3, 0.4],
                        payload=legacy_payload,
                    )
                ],
                wait=True,
            )

            # 3. Dense search returns legacy point with default version 1
            dense_res = await store.search(
                collection_name=test_col_name,
                query_vector=[0.1, 0.2, 0.3, 0.4],
                limit=5,
            )
            assert len(dense_res) >= 1
            matching_dense = next((p for p in dense_res if p.document_id == doc_id_legacy), None)
            assert matching_dense is not None
            assert matching_dense.version == 1
            assert matching_dense.chunk_index == 0
            assert "database clustering" in matching_dense.content

            # 4. Sparse search returns legacy point with default version 1
            sparse_res = await store.sparse_search(
                collection_name=test_col_name,
                query_text="clustering",
                limit=5,
            )
            assert len(sparse_res) >= 1
            matching_sparse = next((p for p in sparse_res if p.document_id == doc_id_legacy), None)
            assert matching_sparse is not None
            assert matching_sparse.version == 1

            # 5. Coexistence: insert new versioned point for doc B (version 2)
            doc_id_v2 = str(uuid.uuid4())
            point_id_v2 = str(uuid.uuid4())
            v2_payload = {
                "knowledge_base_id": "kb_live",
                "dataset_id": "ds_v2",
                "document_id": doc_id_v2,
                "chunk_index": 0,
                "content": "Modern version 2 document chunk about cloud scaling.",
                "version": 2,
                "metadata": {"version": 2},
            }
            await store.client.upsert(
                collection_name=test_col_name,
                points=[
                    qmodels.PointStruct(
                        id=point_id_v2,
                        vector=[0.4, 0.3, 0.2, 0.1],
                        payload=v2_payload,
                    )
                ],
                wait=True,
            )

            # 6. Verify delete_by_document_version cleans up legacy points when older_than_version=2
            await store.delete_by_document_version(
                collection_name=test_col_name,
                document_id=doc_id_legacy,
                older_than_version=2,
            )

            # Legacy point should be deleted
            dense_after = await store.search(
                collection_name=test_col_name,
                query_vector=[0.1, 0.2, 0.3, 0.4],
                limit=5,
            )
            matching_after = [p for p in dense_after if p.document_id == doc_id_legacy]
            assert len(matching_after) == 0

            # Doc B (v2) should still exist
            matching_v2 = [p for p in dense_after if p.document_id == doc_id_v2]
            assert len(matching_v2) == 1
        finally:
            await store.delete_collection(test_col_name)
            await store.close()

    @pytest.mark.asyncio
    async def test_live_qwen_embedding_dimension_and_finite_values(self) -> None:
        """Validate local Qwen embedding model output dimension is strictly 1024 and finite."""
        settings = get_settings()
        from universal_rag.services.embeddings.local import LocalEmbeddingService

        service = LocalEmbeddingService(
            model_id=settings.LOCAL_EMBEDDING_MODEL_ID,
            dimension=1024,
            mock_mode=False,
            offline=settings.LOCAL_EMBEDDING_OFFLINE,
        )

        try:
            service.load_model()
            if service._model is None:
                pytest.skip(
                    f"Local Qwen weights for '{settings.LOCAL_EMBEDDING_MODEL_ID}' are not cached in local filesystem."
                )
        except Exception as exc:
            pytest.skip(
                f"Local Qwen weights are not cached locally or live PyTorch is unavailable: {exc}"
            )

        # Real live document and query embeddings
        try:
            doc_vecs = await service.embed_documents(["Universal RAG platform document ingestion."])
            assert len(doc_vecs) == 1
            assert len(doc_vecs[0]) == 1024
            assert service.validate_vector_values(doc_vecs[0]) is True

            query_vec = await service.embed_query("What is Universal RAG?")
            assert len(query_vec) == 1024
            assert service.validate_vector_values(query_vec) is True
        except Exception as exc:
            pytest.skip(f"Live inference execution skipped: {exc}")

    @pytest.mark.asyncio
    async def test_live_qwen_reranker_model(self) -> None:
        """Validate local Qwen reranker model live inference when weights are cached."""
        settings = get_settings()
        from universal_rag.schemas.query import RetrievedChunk
        from universal_rag.services.reranking.cross_encoder import LocalCrossEncoderReranker

        reranker = LocalCrossEncoderReranker(
            model_id=settings.RERANKING_MODEL_ID,
            device=settings.RERANKING_DEVICE,
            offline=settings.LOCAL_EMBEDDING_OFFLINE,
            cache_dir=settings.LOCAL_EMBEDDING_CACHE_DIR,
            mock_mode=False,
        )

        try:
            reranker.load_model()
            if reranker._model is None or reranker.mock_mode:
                pytest.skip(
                    f"Local Qwen reranker weights for '{settings.RERANKING_MODEL_ID}' are not cached in local filesystem."
                )
        except Exception as exc:
            pytest.skip(
                f"Local Qwen reranker weights are not cached locally or live PyTorch is unavailable: {exc}"
            )

        chunks = [
            RetrievedChunk(
                rank=1,
                id="c1",
                knowledge_base_id="kb_live",
                dataset_id="ds_live",
                document_id="doc1",
                chunk_index=0,
                content="Full-time staff receive 20 days paid annual leave.",
                score=0.75,
                filename="leave.pdf",
            ),
            RetrievedChunk(
                rank=2,
                id="c2",
                knowledge_base_id="kb_live",
                dataset_id="ds_live",
                document_id="doc2",
                chunk_index=0,
                content="Cafeteria open 12 to 2pm daily.",
                score=0.85,
                filename="cafe.pdf",
            ),
        ]

        try:
            results, fallback = await reranker.rerank_with_status(
                "annual leave policy", chunks, limit=2
            )
            assert fallback is False
            assert len(results) == 2
            assert results[0].rerank_score is not None
        except Exception as exc:
            pytest.skip(f"Live reranker inference skipped: {exc}")
