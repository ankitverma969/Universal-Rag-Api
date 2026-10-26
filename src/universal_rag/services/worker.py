"""Background ingestion worker orchestrating document parsing, chunking, embedding, and vector indexing."""

import logging
import math
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from universal_rag.config import Settings
from universal_rag.core.errors import EmbeddingError, NotFoundError, ParsingError
from universal_rag.db.models.document import DocumentStatus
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

    async def process_job(self, job_id: uuid.UUID) -> bool:
        """Execute end-to-end processing for a claimed ingestion job.

        Returns True on successful indexing, False if job was not claimed or failed.
        """
        async with self.session_factory() as session:
            job_repo = IngestionJobRepository(session)
            doc_repo = DocumentRepository(session)
            kb_repo = KnowledgeBaseRepository(session)
            dataset_repo = DatasetRepository(session)

            # 1. Atomically claim job (QUEUED -> RUNNING)
            job = await job_repo.claim_job(job_id)
            if job is None:
                logger.info(
                    "Job %s was not claimed (already running, completed, or cancelled)",
                    job_id,
                )
                return False
            await session.commit()

        # Execute processing inside a new session scope
        async with self.session_factory() as session:
            job_repo = IngestionJobRepository(session)
            doc_repo = DocumentRepository(session)
            kb_repo = KnowledgeBaseRepository(session)
            dataset_repo = DatasetRepository(session)

            doc: Any = None
            kb: Any = None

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

                # 3. Transition Document to PROCESSING
                await doc_repo.update_status(doc.id, status=DocumentStatus.PROCESSING)
                await session.commit()

                # 4. Read file stream from durable storage
                if not doc.file_path:
                    raise NotFoundError("Document storage key", doc.id)

                stream = self.storage.get_file_stream(doc.file_path)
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
                )
                await session.commit()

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

                        # Generate deterministic point ID
                        point_id = str(
                            uuid.uuid5(
                                uuid.NAMESPACE_DNS,
                                f"{kb.id}:{dataset.id}:{doc.id}:{chunk.chunk_index}",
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
                                metadata={
                                    "character_count": chunk.character_count,
                                    "token_estimate": chunk.token_estimate,
                                    "filename": doc.filename,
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
                    )
                    await session.commit()

                # 7. Finalize document and job state
                doc_meta = {
                    **(doc.metadata_payload or {}),
                    "extracted_character_count": len(parsed.text),
                    "parser": parsed.metadata.get("parser"),
                }
                await doc_repo.update_status(
                    doc.id,
                    status=DocumentStatus.INDEXED,
                    chunk_count=total_chunks,
                    metadata_payload=doc_meta,
                )
                await job_repo.mark_completed(job.id, total_chunks=total_chunks)
                await session.commit()

                logger.info(
                    "Document %s ('%s') successfully indexed into Qdrant collection '%s' (%d chunks)",
                    doc.id,
                    doc.filename,
                    kb.qdrant_collection_name,
                    total_chunks,
                )
                return True

            except Exception as exc:
                logger.error("Ingestion job %s failed: %s", job_id, exc)
                safe_err_msg = str(exc)

                # Compensating rollback: delete any partial vectors from Qdrant
                if kb and doc:
                    try:
                        await self.vector_store.delete_by_document_id(
                            kb.qdrant_collection_name, str(doc.id)
                        )
                    except Exception as purge_err:
                        logger.warning(
                            "Compensating vector cleanup failed for doc %s: %s", doc.id, purge_err
                        )

                try:
                    if doc:
                        await doc_repo.update_status(
                            doc.id,
                            status=DocumentStatus.FAILED,
                            error_message=safe_err_msg,
                        )
                    await job_repo.mark_failed(
                        job.id,
                        error_details={"error": safe_err_msg, "category": type(exc).__name__},
                    )
                    await session.commit()
                except Exception as rollback_err:
                    logger.critical(
                        "Failed recording failed state for job %s: %s", job_id, rollback_err
                    )
                    await session.rollback()

                return False
