"""Document management service for upload, durable storage, and metadata."""

import logging
import uuid
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from universal_rag.config import Settings
from universal_rag.core.errors import ConflictError, NotFoundError, ValidationError
from universal_rag.db.models.document import Document, DocumentStatus
from universal_rag.db.models.ingestion import JobStatus, SourceType
from universal_rag.db.repositories.dataset_repo import DatasetRepository
from universal_rag.db.repositories.document_repo import DocumentRepository
from universal_rag.db.repositories.ingestion_job_repo import IngestionJobRepository
from universal_rag.db.repositories.knowledge_base_repo import KnowledgeBaseRepository
from universal_rag.schemas.document import (
    DocumentResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)
from universal_rag.services.audit import AuditService
from universal_rag.services.parsing.registry import ALLOWED_EXTENSIONS
from universal_rag.services.storage.base import BaseDocumentStorage
from universal_rag.vectorstore.base import BaseVectorStore

logger = logging.getLogger(__name__)


class DocumentService:
    """Service orchestrating document upload, storage persistence, and lifecycle."""

    def __init__(
        self,
        session: AsyncSession,
        storage: BaseDocumentStorage,
        vector_store: BaseVectorStore,
        settings: Settings,
        audit_service: AuditService | None = None,
    ) -> None:
        self.session = session
        self.storage = storage
        self.vector_store = vector_store
        self.settings = settings
        self.kb_repo = KnowledgeBaseRepository(session)
        self.dataset_repo = DatasetRepository(session)
        self.doc_repo = DocumentRepository(session)
        self.job_repo = IngestionJobRepository(session)
        self.audit_service = audit_service or AuditService(session)

    def _to_response(self, doc: Document) -> DocumentResponse:
        """Convert ORM Document to response DTO."""
        return DocumentResponse(
            id=str(doc.id),
            dataset_id=str(doc.dataset_id),
            filename=doc.filename,
            content_type=doc.content_type,
            file_size_bytes=doc.file_size_bytes,
            status=doc.status,  # type: ignore[arg-type]
            chunk_count=doc.chunk_count,
            error_message=doc.error_message,
            metadata=doc.metadata_payload or {},
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )

    async def upload_document(
        self,
        knowledge_base_id: uuid.UUID,
        dataset_id: uuid.UUID,
        file: UploadFile,
        actor: str = "admin",
    ) -> DocumentUploadResponse:
        """Validate, store, and enqueue a document for background ingestion."""
        # 1. Verify parent Knowledge Base exists and is active
        kb = await self.kb_repo.get_by_id(knowledge_base_id)
        if kb is None:
            raise NotFoundError("Knowledge Base", knowledge_base_id)
        if not kb.is_active:
            raise ConflictError(
                f"Knowledge Base '{kb.name}' is inactive. Documents cannot be uploaded to inactive knowledge bases.",
                details={"knowledge_base_id": str(knowledge_base_id)},
            )

        # 2. Verify Dataset belongs to this Knowledge Base
        dataset = await self.dataset_repo.get_by_id(dataset_id)
        if dataset is None or dataset.knowledge_base_id != knowledge_base_id:
            raise NotFoundError("Dataset", dataset_id)

        # 3. Sanitize filename and validate format extension
        raw_name = file.filename or "uploaded_document.txt"
        safe_filename = Path(raw_name).name
        ext = Path(safe_filename).suffix.lower()

        if ext not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            raise ValidationError(
                f"Unsupported document format '{ext}'. Supported formats are: {allowed}",
                details={"filename": safe_filename, "supported": list(ALLOWED_EXTENSIONS)},
            )

        content_type = file.content_type or "application/octet-stream"

        # 4. Stream and store file durably while enforcing upload limits & sha256
        storage_meta = await self.storage.save_file(
            stream=file.file,
            filename=safe_filename,
            dataset_id=dataset_id,
            max_size_bytes=self.settings.MAX_UPLOAD_SIZE_BYTES,
            content_type=content_type,
        )

        # 5. Check duplicate upload in this dataset
        existing_doc = await self.doc_repo.get_by_dataset_and_filename(dataset_id, safe_filename)

        try:
            if existing_doc is not None:
                if existing_doc.status == DocumentStatus.PROCESSING:
                    raise ConflictError(
                        f"Document '{safe_filename}' is currently being processed. Wait for completion.",
                        details={
                            "document_id": str(existing_doc.id),
                            "status": existing_doc.status,
                        },
                    )

                # Safe replacement policy: purge old vectors and storage
                logger.info(
                    "Replacing existing document %s ('%s') in collection '%s'",
                    existing_doc.id,
                    safe_filename,
                    kb.qdrant_collection_name,
                )
                try:
                    await self.vector_store.delete_by_document_id(
                        kb.qdrant_collection_name, str(existing_doc.id)
                    )
                except Exception as purge_err:
                    logger.warning(
                        "Vector purge during document replacement warning: %s", purge_err
                    )

                if existing_doc.file_path and existing_doc.file_path != storage_meta.storage_key:
                    await self.storage.delete_file(existing_doc.file_path)

                existing_doc.file_path = storage_meta.storage_key
                existing_doc.file_size_bytes = storage_meta.file_size_bytes
                existing_doc.content_type = storage_meta.content_type
                existing_doc.status = DocumentStatus.PENDING
                existing_doc.chunk_count = 0
                existing_doc.error_message = None
                existing_doc.metadata_payload = {
                    "checksum": storage_meta.sha256_checksum,
                    "replacement_of": str(existing_doc.id),
                }
                doc = existing_doc
            else:
                doc = await self.doc_repo.create(
                    id=uuid.uuid4(),
                    dataset_id=dataset_id,
                    filename=safe_filename,
                    content_type=storage_meta.content_type,
                    file_size_bytes=storage_meta.file_size_bytes,
                    file_path=storage_meta.storage_key,
                    status=DocumentStatus.PENDING,
                    chunk_count=0,
                    metadata_payload={"checksum": storage_meta.sha256_checksum},
                )

            # Create IngestionJob
            job = await self.job_repo.create(
                id=uuid.uuid4(),
                knowledge_base_id=kb.id,
                dataset_id=dataset.id,
                document_id=doc.id,
                source_type=SourceType.FILE_UPLOAD,
                status=JobStatus.QUEUED,
                progress_percentage=0.0,
                processed_chunks=0,
                total_chunks=0,
                error_details=None,
            )
            await self.session.flush()

            await self.audit_service.log_action(
                action="document.upload",
                resource_type="document",
                resource_id=str(doc.id),
                details={
                    "filename": safe_filename,
                    "dataset_id": str(dataset_id),
                    "job_id": str(job.id),
                    "file_size_bytes": storage_meta.file_size_bytes,
                    "actor": actor,
                },
            )

        except Exception as exc:
            # Compensating cleanup: remove stored file if DB insertion failed
            logger.error(
                "Database error while registering document '%s'. Cleaning up stored file: %s",
                safe_filename,
                exc,
            )
            await self.storage.delete_file(storage_meta.storage_key)
            raise

        return DocumentUploadResponse(
            document_id=str(doc.id),
            job_id=str(job.id),
            dataset_id=str(dataset.id),
            filename=doc.filename,
            status=job.status,
            file_size_bytes=doc.file_size_bytes,
            message="Document accepted for ingestion",
        )

    async def list_documents(
        self,
        knowledge_base_id: uuid.UUID,
        dataset_id: uuid.UUID,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[DocumentResponse], int]:
        """Fetch paginated documents scoped to Knowledge Base and Dataset."""
        dataset = await self.dataset_repo.get_by_id(dataset_id)
        if dataset is None or dataset.knowledge_base_id != knowledge_base_id:
            raise NotFoundError("Dataset", dataset_id)

        total = await self.doc_repo.count_by_dataset(dataset_id)
        docs = await self.doc_repo.list_by_dataset(dataset_id, offset=offset, limit=limit)
        return [self._to_response(d) for d in docs], total

    async def get_document(
        self,
        knowledge_base_id: uuid.UUID,
        dataset_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> DocumentResponse:
        """Fetch a single document ensuring correct parent ownership."""
        dataset = await self.dataset_repo.get_by_id(dataset_id)
        if dataset is None or dataset.knowledge_base_id != knowledge_base_id:
            raise NotFoundError("Dataset", dataset_id)

        doc = await self.doc_repo.get_by_id_and_dataset(document_id, dataset_id)
        if doc is None:
            raise NotFoundError("Document", document_id)

        return self._to_response(doc)

    async def get_document_status(
        self,
        knowledge_base_id: uuid.UUID,
        dataset_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> DocumentStatusResponse:
        """Fetch document status and latest ingestion job progress."""
        dataset = await self.dataset_repo.get_by_id(dataset_id)
        if dataset is None or dataset.knowledge_base_id != knowledge_base_id:
            raise NotFoundError("Dataset", dataset_id)

        doc = await self.doc_repo.get_by_id_and_dataset(document_id, dataset_id)
        if doc is None:
            raise NotFoundError("Document", document_id)

        latest_job = await self.job_repo.get_latest_for_document(document_id)

        return DocumentStatusResponse(
            document_id=str(doc.id),
            dataset_id=str(doc.dataset_id),
            filename=doc.filename,
            status=doc.status,  # type: ignore[arg-type]
            chunk_count=doc.chunk_count,
            error_message=doc.error_message,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
            job_id=str(latest_job.id) if latest_job else None,
            job_status=latest_job.status if latest_job else None,
            progress_percentage=latest_job.progress_percentage if latest_job else None,
        )

    async def delete_document(
        self,
        knowledge_base_id: uuid.UUID,
        dataset_id: uuid.UUID,
        document_id: uuid.UUID,
        actor: str = "admin",
    ) -> None:
        """Safely delete a document, drop its Qdrant vectors, and remove the file from storage."""
        kb = await self.kb_repo.get_by_id(knowledge_base_id)
        if kb is None:
            raise NotFoundError("Knowledge Base", knowledge_base_id)

        dataset = await self.dataset_repo.get_by_id(dataset_id)
        if dataset is None or dataset.knowledge_base_id != knowledge_base_id:
            raise NotFoundError("Dataset", dataset_id)

        doc = await self.doc_repo.get_by_id_and_dataset(document_id, dataset_id)
        if doc is None:
            raise NotFoundError("Document", document_id)

        # 1. Purge vectors from Qdrant
        await self.vector_store.delete_by_document_id(kb.qdrant_collection_name, str(document_id))

        # 2. Delete file from storage
        if doc.file_path:
            await self.storage.delete_file(doc.file_path)

        # 3. Delete Document record
        await self.doc_repo.delete_by_id(document_id)
        await self.session.flush()

        await self.audit_service.log_action(
            action="document.delete",
            resource_type="document",
            resource_id=str(document_id),
            details={
                "filename": doc.filename,
                "dataset_id": str(dataset_id),
                "actor": actor,
            },
        )
