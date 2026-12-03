"""Retrieval service coordinating query normalization, dense/sparse/hybrid search, reranking, deduplication, and context assembly."""

import logging
import uuid
from typing import Any, Literal

from qdrant_client.http import models as qmodels
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.config import Settings, get_settings
from universal_rag.core.errors import (
    ConflictError,
    NotFoundError,
    ValidationError,
    VectorStoreError,
)
from universal_rag.db.models.document import Document, DocumentStatus
from universal_rag.db.repositories.dataset_repo import DatasetRepository
from universal_rag.db.repositories.knowledge_base_repo import KnowledgeBaseRepository
from universal_rag.schemas.query import QueryResponse, RetrievedChunk
from universal_rag.services.embeddings.base import BaseLocalEmbeddingProvider
from universal_rag.services.reranking.cross_encoder import LocalCrossEncoderReranker
from universal_rag.services.retrieval.base import BaseReranker, BaseRetriever
from universal_rag.services.retrieval.context_assembly import ContextAssembler
from universal_rag.services.retrieval.deduplication import (
    apply_diversity_selection,
    deduplicate_chunks,
)
from universal_rag.services.retrieval.hybrid import reciprocal_rank_fusion
from universal_rag.services.retrieval.normalization import normalize_query
from universal_rag.vectorstore.base import BaseVectorStore, VectorSearchResult

logger = logging.getLogger(__name__)


class RetrievalService(BaseRetriever):
    """Orchestrates similarity search using local embeddings, Qdrant, reranking, and context budgeting."""

    def __init__(
        self,
        session: AsyncSession,
        vector_store: BaseVectorStore,
        embedding_service: BaseLocalEmbeddingProvider,
        settings: Settings | None = None,
        reranker: BaseReranker | None = None,
    ) -> None:
        self.session = session
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.settings = settings or get_settings()
        self.reranker = reranker or LocalCrossEncoderReranker(
            model_id=self.settings.RERANKING_MODEL_ID,
            device=self.settings.RERANKING_DEVICE,
            offline=self.settings.LOCAL_EMBEDDING_OFFLINE,
            cache_dir=self.settings.LOCAL_EMBEDDING_CACHE_DIR,
            max_candidates=self.settings.RERANKING_MAX_CANDIDATES,
            fallback_to_retrieval=self.settings.RERANKING_FALLBACK_TO_RETRIEVAL,
            mock_mode=self.settings.is_testing,
        )
        self.kb_repo = KnowledgeBaseRepository(session)
        self.dataset_repo = DatasetRepository(session)

    async def retrieve(
        self,
        query: str,
        knowledge_base_id: str,
        dataset_ids: list[str] | None = None,
        limit: int = 5,
        score_threshold: float | None = None,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Implement BaseRetriever interface."""
        kb_uuid = (
            uuid.UUID(knowledge_base_id)
            if isinstance(knowledge_base_id, str)
            else knowledge_base_id
        )
        ds_uuids = (
            [uuid.UUID(d) if isinstance(d, str) else d for d in dataset_ids] if dataset_ids else []
        )
        res = await self.query(
            knowledge_base_id=kb_uuid,
            query=query,
            dataset_ids=ds_uuids,
            limit=limit,
            score_threshold=score_threshold,
            filter_metadata=filter_metadata,
        )
        return res.results

    async def query(
        self,
        knowledge_base_id: uuid.UUID,
        query: str,
        dataset_ids: list[uuid.UUID] | None = None,
        limit: int = 5,
        score_threshold: float | None = None,
        filter_metadata: dict[str, Any] | None = None,
        search_mode: Literal["dense", "sparse", "hybrid"] = "dense",
        enable_reranking: bool = False,
        candidate_pool_size: int | None = None,
        reranker_model_id: str | None = None,
        diversity_mode: Literal["none", "mmr"] = "none",
        mmr_lambda: float = 0.7,
        max_context_tokens: int | None = None,
        max_tokens_per_chunk: int | None = None,
        expand_neighbors: bool = False,
        neighbor_window: int = 1,
    ) -> QueryResponse:
        """Execute validated advanced query flow against target Knowledge Base and optional datasets."""
        stages_executed: list[str] = []

        # 1. Query Normalization (preserve original query while normalizing whitespace and unicode)
        original_query, normalized_query = normalize_query(query)
        stages_executed.append("query_normalization")

        # 2. Verify Knowledge Base exists and is active
        kb = await self.kb_repo.get_by_id(knowledge_base_id)
        if kb is None:
            raise NotFoundError("Knowledge Base", knowledge_base_id)
        if not kb.is_active:
            raise ConflictError(
                f"Knowledge Base '{knowledge_base_id}' is inactive.",
                details={"knowledge_base_id": str(knowledge_base_id), "is_active": False},
            )

        # 3. Verify Dataset IDs if specified
        active_dataset_str_ids: list[str] | None = None
        if dataset_ids:
            active_dataset_str_ids = []
            for ds_id in dataset_ids:
                ds = await self.dataset_repo.get_by_id(ds_id)
                if ds is None or ds.knowledge_base_id != kb.id:
                    raise NotFoundError("Dataset", ds_id)
                is_active = (
                    ds.metadata_payload.get("is_active", True)
                    if isinstance(ds.metadata_payload, dict)
                    else True
                )
                if getattr(ds, "is_active", is_active) is False:
                    raise ValidationError(
                        f"Dataset '{ds_id}' is inactive.",
                        details={"dataset_id": str(ds_id), "is_active": False},
                    )
                active_dataset_str_ids.append(str(ds.id))

        # 4. Verify Qdrant collection exists and has compatible dimension
        collection_name = kb.qdrant_collection_name
        exists = await self.vector_store.collection_exists(collection_name)
        if not exists:
            logger.info(
                "Qdrant collection '%s' does not exist yet; returning empty results.",
                collection_name,
            )
            return QueryResponse(
                knowledge_base_id=str(kb.id),
                query=original_query,
                total_results=0,
                results=[],
                stages_executed=stages_executed,
            )

        collection_dim = await self.vector_store.get_collection_dimension(collection_name)
        if collection_dim is not None and collection_dim != kb.embedding_dimension:
            raise ConflictError(
                f"Qdrant collection dimension mismatch: collection={collection_dim}, kb={kb.embedding_dimension}",
                details={"collection_dim": collection_dim, "kb_dim": kb.embedding_dimension},
            )

        # 5. Candidate Pool Limit Calculation
        pool_limit = candidate_pool_size or max(limit * 2, 20)
        fetch_limit = pool_limit if (enable_reranking or diversity_mode != "none") else limit

        # 6. Branch Execution: Dense, Sparse, or Hybrid
        dense_results: list[VectorSearchResult] = []
        sparse_results: list[VectorSearchResult] = []

        try:
            if search_mode in ("dense", "hybrid"):
                # Generate local query embedding with asymmetric instruction
                query_vector = await self.embedding_service.embed_query(normalized_query)
                dense_results = await self.vector_store.search(
                    collection_name=collection_name,
                    query_vector=query_vector,
                    limit=fetch_limit,
                    dataset_ids=active_dataset_str_ids,
                    score_threshold=score_threshold if search_mode == "dense" else None,
                    filter_criteria=filter_metadata,
                )
                stages_executed.append("dense_search")

            if search_mode in ("sparse", "hybrid"):
                sparse_results = await self.vector_store.sparse_search(
                    collection_name=collection_name,
                    query_text=normalized_query,
                    limit=fetch_limit,
                    dataset_ids=active_dataset_str_ids,
                    filter_criteria=filter_metadata,
                )
                stages_executed.append("sparse_search")
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.error("Vector store search failed on collection '%s': %s", collection_name, exc)
            raise VectorStoreError(
                f"Vector store search failed on collection '{collection_name}': {exc}",
                details={"collection_name": collection_name, "error": str(exc)},
            ) from exc

        if search_mode == "hybrid":
            raw_results = reciprocal_rank_fusion(
                dense_results=dense_results,
                sparse_results=sparse_results,
                k=self.settings.HYBRID_RRF_K,
                dense_weight=self.settings.HYBRID_DENSE_WEIGHT,
                sparse_weight=self.settings.HYBRID_SPARSE_WEIGHT,
                limit=fetch_limit,
            )
            stages_executed.append("hybrid_rrf_fusion")
        elif search_mode == "sparse":
            raw_results = sparse_results
        else:
            raw_results = dense_results

        if not raw_results:
            return QueryResponse(
                knowledge_base_id=str(kb.id),
                query=original_query,
                total_results=0,
                results=[],
                stages_executed=stages_executed,
            )

        # 7. Verify Document state & version isolation in PostgreSQL
        doc_ids_str = {r.document_id for r in raw_results if r.document_id}
        valid_doc_ids: set[str] = set()
        doc_filenames: dict[str, str] = {}
        doc_active_versions: dict[str, int] = {}

        if doc_ids_str:
            parsed_doc_uuids = [uuid.UUID(d) for d in doc_ids_str if d]
            stmt = select(Document.id, Document.status, Document.filename, Document.version).where(
                Document.id.in_(parsed_doc_uuids)
            )
            doc_rows = (await self.session.execute(stmt)).all()
            for row in doc_rows:
                if row.status == DocumentStatus.INDEXED:
                    valid_doc_ids.add(str(row.id))
                    doc_filenames[str(row.id)] = row.filename
                    doc_active_versions[str(row.id)] = row.version

        # 8. Build Candidate RetrievedChunk pool with version verification
        candidate_chunks: list[RetrievedChunk] = []
        rank = 1
        for r in raw_results:
            if r.document_id and r.document_id not in valid_doc_ids:
                logger.warning(
                    "Skipping stale vector point %s: doc %s not INDEXED", r.id, r.document_id
                )
                continue

            active_ver = doc_active_versions.get(r.document_id)
            if active_ver is not None and isinstance(active_ver, int):
                point_ver = getattr(r, "version", None)
                if point_ver is None:
                    try:
                        point_ver = int(r.metadata.get("version", 1))
                    except (ValueError, TypeError):
                        point_ver = 1
                if isinstance(point_ver, int) and point_ver != active_ver:
                    logger.warning(
                        "Skipping point %s: version %s != active %s", r.id, point_ver, active_ver
                    )
                    continue

            metadata = dict(r.metadata)
            dense_s = metadata.pop("_dense_score", None) or (
                r.score if search_mode == "dense" else None
            )
            sparse_s = metadata.pop("_sparse_score", None) or (
                r.score if search_mode == "sparse" else None
            )
            filename = doc_filenames.get(r.document_id) or str(metadata.get("filename", ""))
            page_number = metadata.get("page_number")

            candidate_chunks.append(
                RetrievedChunk(
                    rank=rank,
                    id=r.id,
                    knowledge_base_id=r.knowledge_base_id or str(kb.id),
                    dataset_id=r.dataset_id,
                    document_id=r.document_id,
                    chunk_index=r.chunk_index,
                    content=r.content,
                    score=r.score,
                    dense_score=dense_s,
                    sparse_score=sparse_s,
                    filename=filename,
                    page_number=page_number,
                    metadata=metadata,
                )
            )
            rank += 1

        if not candidate_chunks:
            return QueryResponse(
                knowledge_base_id=str(kb.id),
                query=original_query,
                total_results=0,
                results=[],
                stages_executed=stages_executed,
            )

        # 9. Context Deduplication (remove exact duplicates and near-identical passages)
        deduped = deduplicate_chunks(candidate_chunks)
        stages_executed.append("deduplication")

        # 10. Diversity Selection (MMR)
        diverse_pool = apply_diversity_selection(
            deduped,
            limit=fetch_limit,
            mode=diversity_mode,
            mmr_lambda=mmr_lambda,
        )
        if diversity_mode == "mmr":
            stages_executed.append("diversity_mmr")

        # 11. Cross-Encoder Reranking
        reranking_fallback_used = False
        should_rerank = enable_reranking or self.settings.RERANKING_ENABLED
        if should_rerank:
            rerank_target = self.reranker
            if reranker_model_id and reranker_model_id != getattr(self.reranker, "model_id", None):
                rerank_target = LocalCrossEncoderReranker(
                    model_id=reranker_model_id,
                    device=self.settings.RERANKING_DEVICE,
                    offline=self.settings.LOCAL_EMBEDDING_OFFLINE,
                    cache_dir=self.settings.LOCAL_EMBEDDING_CACHE_DIR,
                    max_candidates=self.settings.RERANKING_MAX_CANDIDATES,
                    fallback_to_retrieval=self.settings.RERANKING_FALLBACK_TO_RETRIEVAL,
                    mock_mode=self.settings.is_testing,
                )

            reranked, fallback_used = await rerank_target.rerank_with_status(
                query=normalized_query,
                chunks=diverse_pool,
                limit=limit,
            )
            reranking_fallback_used = fallback_used
            if fallback_used:
                stages_executed.append("reranking_fallback")
            else:
                stages_executed.append("reranking")
            working_chunks = reranked
        else:
            working_chunks = diverse_pool[:limit]
            for idx, c in enumerate(working_chunks, start=1):
                c.rank = idx

        # 12. Neighboring-Chunk Expansion
        if expand_neighbors and working_chunks:
            working_chunks = await self._expand_neighboring_chunks(
                collection_name=collection_name,
                chunks=working_chunks,
                neighbor_window=neighbor_window,
                doc_active_versions=doc_active_versions,
            )
            stages_executed.append("neighbor_expansion")

        # 13. Token-Budgeted Context Assembly
        assembled_context: str | None = None
        total_context_tokens: int | None = None
        tokenizer_name: str | None = None

        if max_context_tokens is not None:
            assembler = ContextAssembler()
            (
                assembled_context,
                total_context_tokens,
                tokenizer_name,
                budgeted_chunks,
            ) = assembler.assemble(
                chunks=working_chunks,
                max_context_tokens=max_context_tokens,
                max_tokens_per_chunk=max_tokens_per_chunk,
            )
            working_chunks = budgeted_chunks
            stages_executed.append("context_assembly")

        return QueryResponse(
            knowledge_base_id=str(kb.id),
            query=original_query,
            total_results=len(working_chunks),
            results=working_chunks,
            assembled_context=assembled_context,
            total_context_tokens=total_context_tokens,
            tokenizer_name=tokenizer_name,
            stages_executed=stages_executed,
            reranking_fallback_used=reranking_fallback_used,
        )

    async def _expand_neighboring_chunks(
        self,
        collection_name: str,
        chunks: list[RetrievedChunk],
        neighbor_window: int,
        doc_active_versions: dict[str, int],
    ) -> list[RetrievedChunk]:
        """Fetch adjacent chunks from the same document version preserving document order."""
        if not chunks:
            return chunks

        expanded: list[RetrievedChunk] = []
        existing_keys = {(c.document_id, c.chunk_index) for c in chunks}

        # Focus expansion on top chunks
        for primary_chunk in chunks:
            expanded.append(primary_chunk)
            doc_id = primary_chunk.document_id
            active_ver = doc_active_versions.get(doc_id)
            if active_ver is None:
                continue

            target_indices = [
                primary_chunk.chunk_index + offset
                for offset in range(-neighbor_window, neighbor_window + 1)
                if offset != 0 and (primary_chunk.chunk_index + offset) >= 0
            ]

            for t_idx in target_indices:
                if (doc_id, t_idx) in existing_keys:
                    continue

                # Query vector store for neighbor point
                try:
                    q_client = getattr(self.vector_store, "client", None)
                    if q_client is not None:
                        must_conds: list[Any] = [
                            qmodels.FieldCondition(
                                key="document_id", match=qmodels.MatchValue(value=doc_id)
                            ),
                            qmodels.FieldCondition(
                                key="chunk_index", match=qmodels.MatchValue(value=t_idx)
                            ),
                        ]
                        if active_ver == 1:
                            must_conds.append(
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
                            must_conds.append(
                                qmodels.FieldCondition(
                                    key="version", match=qmodels.MatchValue(value=active_ver)
                                )
                            )
                        pts, _ = await q_client.scroll(
                            collection_name=collection_name,
                            scroll_filter=qmodels.Filter(must=must_conds),
                            limit=1,
                            with_payload=True,
                            with_vectors=False,
                        )
                        if pts:
                            p = pts[0]
                            payload = dict(p.payload or {})
                            neighbor_chunk = RetrievedChunk(
                                rank=len(expanded) + 1,
                                id=str(p.id),
                                knowledge_base_id=primary_chunk.knowledge_base_id,
                                dataset_id=primary_chunk.dataset_id,
                                document_id=doc_id,
                                chunk_index=t_idx,
                                content=str(payload.get("content", "")),
                                score=round(primary_chunk.score * 0.95, 4),  # Scaled neighbor score
                                filename=primary_chunk.filename,
                                page_number=payload.get("page_number"),
                                metadata=dict(payload.get("metadata", {})),
                            )
                            expanded.append(neighbor_chunk)
                            existing_keys.add((doc_id, t_idx))
                except Exception as exc:
                    logger.debug("Neighbor expansion fetch skipped for index %d: %s", t_idx, exc)

        return expanded
