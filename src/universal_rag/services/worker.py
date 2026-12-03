"""Background ingestion worker orchestrating document parsing, chunking, embedding, and vector indexing."""

import asyncio
import inspect
import logging
import math
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from universal_rag.config import Settings
from universal_rag.core.errors import EmbeddingError, NotFoundError, ParsingError, ValidationError
from universal_rag.db.models.document import DocumentStatus
from universal_rag.db.models.ingestion import JobStatus
from universal_rag.db.repositories.dataset_repo import DatasetRepository
from universal_rag.db.repositories.document_repo import DocumentRepository
from universal_rag.db.repositories.ingestion_job_repo import IngestionJobRepository
from universal_rag.db.repositories.knowledge_base_repo import KnowledgeBaseRepository
from universal_rag.services.chunking.text_chunker import TextChunker
from universal_rag.services.embeddings.base import BaseLocalEmbeddingProvider
from universal_rag.services.parsing.registry import DOCUMENT_PARSER_REGISTRY
from universal_rag.services.storage.base import BaseDocumentStorage
from universal_rag.vectorstore.base import BaseVectorStore, VectorPoint

logger = logging.getLogger(__name__)


class IngestionWorker:
    """Worker handling asynchronous document processing pipeline."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        storage: BaseDocumentStorage,
        vector_store: BaseVectorStore,
        embedding_service: BaseLocalEmbeddingProvider,
        settings: Settings,
        chunker: TextChunker | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.storage = storage
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.settings = settings
        self.chunker = chunker or TextChunker(
            chunk_size=settings.DEFAULT_CHUNK_SIZE,
            chunk_overlap=settings.DEFAULT_CHUNK_OVERLAP,
        )

    async def _safe_file_exists(self, file_path: str) -> bool:
        """Helper to invoke storage file_exists whether synchronous or coroutine."""
        if not hasattr(self.storage, "file_exists"):
            return True
        check_call = self.storage.file_exists(file_path)
        return bool(await check_call if inspect.isawaitable(check_call) else check_call)

    async def _safe_delete_storage_file(self, file_path: str) -> bool:
        """Helper to invoke storage delete_file whether synchronous or coroutine.

        Returns True if deletion succeeded or file is already absent, False on real failure.
        """
        try:
            if hasattr(self.storage, "file_exists") and not await self._safe_file_exists(file_path):
                return True
            call_res = self.storage.delete_file(file_path)
            res: bool = await call_res if inspect.isawaitable(call_res) else bool(call_res)
            if not res and hasattr(self.storage, "file_exists"):
                return not await self._safe_file_exists(file_path)
            return res
        except Exception as exc:
            logger.warning("Storage file deletion error for '%s': %s", file_path, exc)
            return False

    async def process_job(self, job_id: uuid.UUID) -> bool:
        """Execute end-to-end processing for a claimed ingestion job.

        Returns True on successful indexing, False if job was not claimed or failed.
        """
        async with self.session_factory() as session:
            job_repo = IngestionJobRepository(session)
            doc_repo = DocumentRepository(session)
            kb_repo = KnowledgeBaseRepository(session)
            dataset_repo = DatasetRepository(session)

            # 1. Atomically claim job (QUEUED -> RUNNING with lease)
            job = await job_repo.claim_job(
                job_id, lease_duration_seconds=self.settings.JOB_LEASE_SECONDS
            )
            if job is None:
                logger.info(
                    "Job %s was not claimed (already running with valid lease, completed, or cancelled)",
                    job_id,
                )
                return False

            doc: Any = None
            kb: Any = None
            target_version: int = 1

            try:
                # 2. Fetch related models
                if job.document_id is None:
                    raise NotFoundError("IngestionJob Document", job_id)

                doc = await doc_repo.get_by_id(job.document_id)
                if doc is None:
                    raise NotFoundError("Document", job.document_id)

                kb = await kb_repo.get_by_id(job.knowledge_base_id)
                if kb is None:
                    raise NotFoundError("Knowledge Base", job.knowledge_base_id)

                dataset = await dataset_repo.get_by_id(job.dataset_id)
                if dataset is None:
                    raise NotFoundError("Dataset", job.dataset_id)

                # Determine target version and source file
                raw_target_ver = getattr(job, "target_version", None)
                target_version = (
                    raw_target_ver
                    if isinstance(raw_target_ver, int)
                    else (doc.version if isinstance(doc.version, int) else 1)
                )

                raw_target_path = getattr(job, "target_file_path", None)
                target_file_path = raw_target_path if isinstance(raw_target_path, str) else None
                source_file_path = target_file_path or doc.file_path
                if not source_file_path or not isinstance(source_file_path, str):
                    raise NotFoundError("Document storage key", doc.id)

                # 3. Transition Document status:
                # Only transition to PROCESSING if document is not currently INDEXED.
                # If document is already INDEXED (a replacement upload), it remains INDEXED
                # so live queries continue returning results from the previous valid version!
                if doc.status != DocumentStatus.INDEXED:
                    await doc_repo.update_status(doc.id, status=DocumentStatus.PROCESSING)

                # 4. Read file stream from durable storage
                stream = self.storage.get_file_stream(source_file_path)
                with stream:
                    parsed = DOCUMENT_PARSER_REGISTRY.parse(stream, doc.filename, doc.content_type)

                # 5. Chunk extracted text
                if parsed.page_texts and len(parsed.page_texts) > 1:
                    chunks = self.chunker.split_page_aware_document(
                        parsed.page_texts, metadata={"filename": doc.filename}
                    )
                else:
                    chunks = self.chunker.split_text(
                        parsed.text, metadata={"filename": doc.filename}
                    )

                if not chunks:
                    raise ParsingError(
                        f"Document '{doc.filename}' yielded zero text chunks after parsing."
                    )

                total_chunks = len(chunks)
                await job_repo.update_progress(
                    job.id,
                    progress_percentage=0.0,
                    processed_chunks=0,
                    total_chunks=total_chunks,
                    lease_duration_seconds=self.settings.JOB_LEASE_SECONDS,
                )

                # 6. Generate local embeddings in bounded batches and upsert to Qdrant
                batch_size = self.settings.LOCAL_EMBEDDING_BATCH_SIZE
                processed_count = 0

                for i in range(0, total_chunks, batch_size):
                    batch = chunks[i : i + batch_size]
                    texts = [c.content for c in batch]
                    vectors = await self.embedding_service.embed_documents(texts)

                    if len(vectors) != len(batch):
                        raise EmbeddingError(
                            f"Embedding count mismatch: expected {len(batch)}, received {len(vectors)}"
                        )

                    batch_points: list[VectorPoint] = []
                    for chunk, vec in zip(batch, vectors, strict=True):
                        # Validate dimension
                        if len(vec) != kb.embedding_dimension:
                            raise EmbeddingError(
                                f"Vector dimension mismatch: expected {kb.embedding_dimension}, received {len(vec)}"
                            )
                        # Validate finite numeric values
                        if not all(
                            isinstance(x, (int, float)) and not math.isnan(x) and not math.isinf(x)
                            for x in vec
                        ):
                            raise EmbeddingError("Vector contains NaN or infinite values.")

                        # Generate deterministic point ID incorporating target_version
                        point_id = str(
                            uuid.uuid5(
                                uuid.NAMESPACE_DNS,
                                f"{kb.id}:{dataset.id}:{doc.id}:v{target_version}:{chunk.chunk_index}",
                            )
                        )
                        batch_points.append(
                            VectorPoint(
                                id=point_id,
                                vector=vec,
                                knowledge_base_id=str(kb.id),
                                dataset_id=str(dataset.id),
                                document_id=str(doc.id),
                                chunk_index=chunk.chunk_index,
                                content=chunk.content,
                                version=target_version,
                                metadata={
                                    "character_count": chunk.character_count,
                                    "token_estimate": chunk.token_estimate,
                                    "filename": doc.filename,
                                    "version": target_version,
                                    "page_number": chunk.metadata.get("page_number"),
                                },
                            )
                        )

                    # Upsert batch into Qdrant collection
                    await self.vector_store.upsert(kb.qdrant_collection_name, batch_points)

                    processed_count += len(batch)
                    progress = round((processed_count / total_chunks) * 100.0, 1)
                    await job_repo.update_progress(
                        job.id,
                        progress_percentage=progress,
                        processed_chunks=processed_count,
                        total_chunks=total_chunks,
                        lease_duration_seconds=self.settings.JOB_LEASE_SECONDS,
                    )

                # 7. Atomic PostgreSQL version activation
                old_file_path = (
                    doc.file_path
                    if (target_file_path and doc.file_path != target_file_path)
                    else None
                )
                raw_old_ver = getattr(doc, "version", 1)
                old_version = raw_old_ver if isinstance(raw_old_ver, int) else 1

                doc_meta = {
                    **(doc.metadata_payload or {}),
                    "extracted_character_count": len(parsed.text),
                    "parser": parsed.metadata.get("parser"),
                }
                activated_doc = await doc_repo.activate_version(
                    document_id=doc.id,
                    version=target_version,
                    file_path=source_file_path,
                    chunk_count=total_chunks,
                    metadata_payload=doc_meta,
                )
                if activated_doc is None:
                    # Obsolete version: a newer version was activated while this worker was processing
                    logger.warning(
                        "Document %s was already superseded by a newer version; aborting activation of v%d",
                        doc.id,
                        target_version,
                    )
                    await self.vector_store.delete_by_document_version(
                        kb.qdrant_collection_name,
                        str(doc.id),
                        version=target_version,
                    )
                    if target_file_path and target_file_path != doc.file_path:
                        await self._safe_delete_storage_file(target_file_path)
                    await job_repo.record_failure(
                        job.id,
                        error_category="StaleVersionActivationError",
                        error_message=f"Version {target_version} was superseded before activation.",
                        is_permanent=True,
                    )
                    await session.commit()
                    return False

                await job_repo.mark_completed(job.id, total_chunks=total_chunks)
                await session.commit()

                logger.info(
                    "Document %s ('%s') v%d successfully activated in collection '%s' (%d chunks)",
                    doc.id,
                    doc.filename,
                    target_version,
                    kb.qdrant_collection_name,
                    total_chunks,
                )

                # 8. Post-activation cleanup of obsolete version resources
                if old_version and old_version < target_version:
                    try:
                        await self.vector_store.delete_by_document_version(
                            kb.qdrant_collection_name,
                            str(doc.id),
                            older_than_version=target_version,
                        )
                        logger.info(
                            "Purged obsolete vectors for doc %s older than v%d",
                            doc.id,
                            target_version,
                        )
                    except Exception as purge_err:
                        logger.warning(
                            "Obsolete vector purge failed for doc %s: %s. Recording pending cleanup.",
                            doc.id,
                            purge_err,
                        )
                        async with self.session_factory() as cleanup_session:
                            c_repo = DocumentRepository(cleanup_session)
                            doc_record = await c_repo.get_by_id(doc.id)
                            if doc_record:
                                meta = dict(doc_record.metadata_payload or {})
                                pending = meta.get("pending_cleanup", [])
                                pending.append(
                                    {"type": "vector", "older_than_version": target_version}
                                )
                                meta["pending_cleanup"] = pending
                                doc_record.metadata_payload = meta
                                await cleanup_session.commit()

                    if old_file_path:
                        deleted = await self._safe_delete_storage_file(old_file_path)
                        if deleted:
                            logger.info("Purged obsolete physical file '%s'", old_file_path)
                        else:
                            logger.warning(
                                "Obsolete file cleanup failed for '%s'. Recording pending cleanup.",
                                old_file_path,
                            )
                            async with self.session_factory() as cleanup_session:
                                c_repo = DocumentRepository(cleanup_session)
                                doc_record = await c_repo.get_by_id(doc.id)
                                if doc_record:
                                    meta = dict(doc_record.metadata_payload or {})
                                    pending = meta.get("pending_cleanup", [])
                                    pending.append({"type": "file", "path": old_file_path})
                                    meta["pending_cleanup"] = pending
                                    doc_record.metadata_payload = meta
                                    await cleanup_session.commit()

                return True

            except Exception as exc:
                logger.error("Ingestion job %s failed: %s", job_id, exc)
                safe_err_msg = str(exc)

                # Compensating rollback: delete vectors from Qdrant
                if kb and doc:
                    try:
                        if doc.status == DocumentStatus.INDEXED and target_version > 1:
                            # Preserve active version points! Only purge unactivated target version points.
                            await self.vector_store.delete_by_document_version(
                                kb.qdrant_collection_name,
                                str(doc.id),
                                version=target_version,
                            )
                        else:
                            await self.vector_store.delete_by_document_id(
                                kb.qdrant_collection_name, str(doc.id)
                            )
                    except Exception as purge_err:
                        logger.warning(
                            "Compensating vector cleanup failed for doc %s: %s",
                            doc.id,
                            purge_err,
                        )

                # Clean up unactivated replacement file from storage
                if (
                    target_file_path
                    and doc
                    and isinstance(doc.file_path, str)
                    and target_file_path != doc.file_path
                ):
                    await self._safe_delete_storage_file(target_file_path)

                try:
                    is_permanent = isinstance(exc, (ValidationError, ParsingError, NotFoundError))
                    failed_job = await job_repo.record_failure(
                        job.id,
                        error_category=type(exc).__name__,
                        error_message=safe_err_msg,
                        is_permanent=is_permanent,
                    )
                    if doc:
                        # If the document is already active in INDEXED state, preserve its active status!
                        if doc.status == DocumentStatus.INDEXED:
                            logger.info(
                                "Preserved active INDEXED version for document %s despite replacement failure",
                                doc.id,
                            )
                        else:
                            if failed_job and failed_job.status == JobStatus.FAILED:
                                await doc_repo.update_status(
                                    doc.id,
                                    status=DocumentStatus.FAILED,
                                    error_message=safe_err_msg,
                                )
                            else:
                                await doc_repo.update_status(
                                    doc.id,
                                    status=DocumentStatus.PENDING,
                                    error_message=f"Queued for retry: {safe_err_msg}",
                                )
                    await session.commit()
                except Exception as rollback_err:
                    logger.critical(
                        "Failed recording failure state for job %s: %s", job_id, rollback_err
                    )
                    await session.rollback()

                return False

    async def dispatch_runnable_jobs(self, batch_size: int = 10) -> list[uuid.UUID]:
        """Query and claim all runnable or expired-lease jobs."""
        async with self.session_factory() as session:
            job_repo = IngestionJobRepository(session)
            runnable = await job_repo.find_runnable_jobs(limit=batch_size)
            job_ids = [j.id for j in runnable]

        dispatched: list[uuid.UUID] = []
        for jid in job_ids:
            success = await self.process_job(jid)
            if success:
                dispatched.append(jid)
        return dispatched

    async def recover_stuck_jobs(self, batch_size: int = 10) -> list[uuid.UUID]:
        """Find and re-execute stuck or abandoned ingestion jobs.

        Reclaims un-dispatched queued jobs and expired running jobs.
        """
        async with self.session_factory() as session:
            job_repo = IngestionJobRepository(session)
            stuck_jobs = await job_repo.find_recoverable_jobs(
                limit=batch_size,
                undispatched_timeout_seconds=self.settings.JOB_RECOVERY_INTERVAL_SECONDS,
            )
            job_ids = [j.id for j in stuck_jobs]

        recovered: list[uuid.UUID] = []
        for jid in job_ids:
            logger.info("Attempting recovery of stuck ingestion job %s", jid)
            success = await self.process_job(jid)
            if success:
                recovered.append(jid)
        return recovered

    async def reconcile_pending_cleanups(self, batch_size: int = 10) -> int:
        """Scan and drain pending obsolete vector and file cleanups.

        Ensures failed post-activation cleanups are safely retried until completed.
        Preserves concurrently added cleanups and bounds retries to prevent infinite loops.
        Returns the count of successfully executed cleanup actions.
        """
        async with self.session_factory() as session:
            doc_repo = DocumentRepository(session)
            docs = await doc_repo.find_documents_with_pending_cleanup(limit=batch_size)
            doc_data: list[tuple[uuid.UUID, uuid.UUID, list[dict[str, Any]]]] = []
            for doc in docs:
                meta = dict(doc.metadata_payload or {})
                cleanups = [
                    c
                    for c in meta.get("pending_cleanup", [])
                    if isinstance(c, dict) and not c.get("unrecoverable")
                ]
                if cleanups:
                    doc_data.append((doc.id, doc.dataset_id, cleanups))

        actions_reconciled = 0
        for doc_id, dataset_id, cleanups in doc_data:
            succeeded_cleanups: list[dict[str, Any]] = []
            failed_cleanups: list[dict[str, Any]] = []
            collection_name: str | None = None
            has_vector_cleanup = any(c.get("type") == "vector" for c in cleanups)
            if has_vector_cleanup:
                async with self.session_factory() as session:
                    ds_repo = DatasetRepository(session)
                    kb_repo = KnowledgeBaseRepository(session)
                    dataset = await ds_repo.get_by_id(dataset_id)
                    if dataset:
                        kb = await kb_repo.get_by_id(dataset.knowledge_base_id)
                        if kb:
                            collection_name = kb.qdrant_collection_name

            for action in cleanups:
                action_type = action.get("type")
                if action_type == "vector":
                    older_than = action.get("older_than_version")
                    if collection_name and older_than is not None:
                        try:
                            await self.vector_store.delete_by_document_version(
                                collection_name,
                                str(doc_id),
                                older_than_version=int(older_than),
                            )
                            actions_reconciled += 1
                            succeeded_cleanups.append(action)
                            logger.info(
                                "Reconciled pending vector cleanup for doc %s older than v%d",
                                doc_id,
                                older_than,
                            )
                        except Exception as purge_err:
                            retry_count = int(action.get("retry_count", 0)) + 1
                            action_copy = dict(action)
                            action_copy["retry_count"] = retry_count
                            action_copy["last_error"] = str(purge_err)
                            if retry_count >= 5:
                                action_copy["unrecoverable"] = True
                                logger.critical(
                                    "Pending vector cleanup for doc %s exceeded max retries (%d): %s",
                                    doc_id,
                                    5,
                                    purge_err,
                                )
                            else:
                                logger.warning(
                                    "Reconcile vector purge retry failed for doc %s: %s (attempt %d/5)",
                                    doc_id,
                                    purge_err,
                                    retry_count,
                                )
                            failed_cleanups.append(action_copy)
                    else:
                        action_copy = dict(action)
                        action_copy["unrecoverable"] = True
                        action_copy["last_error"] = "Missing collection or older_than_version"
                        failed_cleanups.append(action_copy)

                elif action_type == "file":
                    file_path = action.get("path")
                    if file_path:
                        # Guard against path traversal in recorded file paths
                        if file_path.startswith(("/", "\\")) or ".." in file_path:
                            logger.error(
                                "Rejected path traversal in pending cleanup file '%s' for doc %s",
                                file_path,
                                doc_id,
                            )
                            action_copy = dict(action)
                            action_copy["unrecoverable"] = True
                            action_copy["last_error"] = "Path traversal rejected"
                            failed_cleanups.append(action_copy)
                            continue

                        deleted = await self._safe_delete_storage_file(file_path)
                        if deleted:
                            actions_reconciled += 1
                            succeeded_cleanups.append(action)
                            logger.info(
                                "Reconciled pending file cleanup for doc %s path '%s'",
                                doc_id,
                                file_path,
                            )
                        else:
                            retry_count = int(action.get("retry_count", 0)) + 1
                            action_copy = dict(action)
                            action_copy["retry_count"] = retry_count
                            action_copy["last_error"] = "File deletion failed"
                            if retry_count >= 5:
                                action_copy["unrecoverable"] = True
                                logger.critical(
                                    "Pending file cleanup for doc %s exceeded max retries (%d): '%s'",
                                    doc_id,
                                    5,
                                    file_path,
                                )
                            else:
                                logger.warning(
                                    "Reconcile file cleanup retry failed for doc %s path '%s' (attempt %d/5)",
                                    doc_id,
                                    file_path,
                                    retry_count,
                                )
                            failed_cleanups.append(action_copy)
                    else:
                        action_copy = dict(action)
                        action_copy["unrecoverable"] = True
                        action_copy["last_error"] = "Missing file path"
                        failed_cleanups.append(action_copy)
                else:
                    logger.warning(
                        "Unrecognized pending cleanup action type for doc %s: %s",
                        doc_id,
                        action,
                    )
                    action_copy = dict(action)
                    action_copy["unrecoverable"] = True
                    action_copy["last_error"] = f"Unknown action type: {action_type}"
                    failed_cleanups.append(action_copy)

            # Update document metadata payload preserving any concurrent additions
            async with self.session_factory() as session:
                doc_repo = DocumentRepository(session)
                doc_record = await doc_repo.get_by_id(doc_id)
                if doc_record:
                    meta = dict(doc_record.metadata_payload or {})
                    current_pending = list(meta.get("pending_cleanup", []))
                    updated_pending: list[dict[str, Any]] = []

                    for item in current_pending:
                        if not isinstance(item, dict):
                            continue
                        # Did this item succeed in this reconciliation cycle?
                        if any(
                            s.get("type") == item.get("type")
                            and s.get("path") == item.get("path")
                            and s.get("older_than_version") == item.get("older_than_version")
                            for s in succeeded_cleanups
                        ):
                            continue

                        # Did this item fail and receive an updated retry state?
                        matching_failed = next(
                            (
                                f
                                for f in failed_cleanups
                                if f.get("type") == item.get("type")
                                and f.get("path") == item.get("path")
                                and f.get("older_than_version") == item.get("older_than_version")
                            ),
                            None,
                        )
                        if matching_failed:
                            updated_pending.append(matching_failed)
                        else:
                            # Concurrently added or untouched item -> preserve!
                            updated_pending.append(item)

                    if updated_pending:
                        meta["pending_cleanup"] = updated_pending
                    else:
                        meta.pop("pending_cleanup", None)
                    doc_record.metadata_payload = meta
                    await session.commit()

        return actions_reconciled

    async def run_worker_loop(
        self,
        stop_event: asyncio.Event | None = None,
        poll_interval_seconds: float = 2.0,
    ) -> None:
        """Continuous worker daemon loop polling and dispatching runnable ingestion jobs."""
        logger.info(
            "Starting ingestion worker loop daemon (poll_interval=%.1fs)", poll_interval_seconds
        )
        while stop_event is None or not stop_event.is_set():
            try:
                dispatched = await self.dispatch_runnable_jobs(batch_size=5)
                if dispatched:
                    logger.info("Worker daemon processed %d jobs in cycle", len(dispatched))
                cleaned = await self.reconcile_pending_cleanups(batch_size=5)
                if cleaned > 0:
                    logger.info("Worker daemon reconciled %d pending cleanup tasks", cleaned)
            except Exception as loop_err:
                logger.error("Error in worker polling daemon cycle: %s", loop_err, exc_info=True)

            try:
                if stop_event:
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_seconds)
                        break
                    except TimeoutError:
                        pass
                else:
                    await asyncio.sleep(poll_interval_seconds)
            except asyncio.CancelledError:
                logger.info("Worker loop received cancellation, shutting down cleanly.")
                break
