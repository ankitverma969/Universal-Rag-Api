"""Universal RAG API Application Factory and Lifespan."""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from universal_rag.api.router import api_v1_router
from universal_rag.api.v1.health import router as root_health_router
from universal_rag.config import Settings, get_settings
from universal_rag.core.errors import register_exception_handlers
from universal_rag.db.session import create_engine, create_session_factory
from universal_rag.logging import setup_logging
from universal_rag.vectorstore.qdrant import QdrantVectorStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application resource lifecycles (database engine, vector client)."""
    settings: Settings = app.state.settings

    # Initialize structured logging
    setup_logging(environment=settings.ENVIRONMENT, debug=settings.DEBUG)
    logger.info(
        "Initializing %s v%s in %s mode",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.ENVIRONMENT,
    )

    # Database engine and sessionmaker setup
    engine = None
    vector_store = None

    if not settings.is_testing:
        try:
            engine = create_engine(settings)
            app.state.db_engine = engine
            app.state.session_factory = create_session_factory(engine)
            logger.info("Configured PostgreSQL connection pool.")
        except Exception as exc:
            logger.warning("Could not establish PostgreSQL connection pool on startup: %s", exc)

        try:
            vector_store = QdrantVectorStore(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY,
                timeout=settings.QDRANT_TIMEOUT_SECONDS,
            )
            app.state.vector_store = vector_store
            logger.info("Configured Qdrant vector store client.")
        except Exception as exc:
            logger.warning("Could not establish Qdrant client on startup: %s", exc)

    # Attach storage and local embedding service to app.state
    from universal_rag.services.embeddings.local import LocalEmbeddingService
    from universal_rag.services.storage.local import LocalStorage

    app.state.document_storage = LocalStorage(settings.STORAGE_LOCAL_DIR)
    app.state.embedding_service = LocalEmbeddingService(
        model_id=settings.LOCAL_EMBEDDING_MODEL_ID,
        dimension=settings.LOCAL_EMBEDDING_DIMENSION,
        device=settings.LOCAL_EMBEDDING_DEVICE,
        batch_size=settings.LOCAL_EMBEDDING_BATCH_SIZE,
        normalize=settings.LOCAL_EMBEDDING_NORMALIZE,
        query_prefix=settings.LOCAL_EMBEDDING_QUERY_PREFIX,
        cache_dir=settings.LOCAL_EMBEDDING_CACHE_DIR,
        mock_mode=settings.is_testing,
        offline=settings.LOCAL_EMBEDDING_OFFLINE,
    )

    from universal_rag.services.reranking.cross_encoder import LocalCrossEncoderReranker

    app.state.reranker = LocalCrossEncoderReranker(
        model_id=settings.RERANKING_MODEL_ID,
        device=settings.RERANKING_DEVICE,
        offline=settings.LOCAL_EMBEDDING_OFFLINE,
        cache_dir=settings.LOCAL_EMBEDDING_CACHE_DIR,
        max_candidates=settings.RERANKING_MAX_CANDIDATES,
        fallback_to_retrieval=settings.RERANKING_FALLBACK_TO_RETRIEVAL,
        mock_mode=settings.is_testing,
    )

    worker_task: asyncio.Task[Any] | None = None
    worker_stop_event = asyncio.Event()

    if settings.RUN_WORKER_IN_PROCESS and getattr(app.state, "session_factory", None) is not None:
        from universal_rag.services.worker import IngestionWorker

        in_process_worker = IngestionWorker(
            session_factory=app.state.session_factory,
            storage=app.state.document_storage,
            vector_store=app.state.vector_store,
            embedding_service=app.state.embedding_service,
            settings=settings,
        )
        worker_task = asyncio.create_task(
            in_process_worker.run_worker_loop(
                stop_event=worker_stop_event,
                poll_interval_seconds=settings.WORKER_POLL_INTERVAL_SECONDS,
            )
        )
        logger.info("Launched in-process ingestion worker task.")

    yield

    # Clean shutdown
    logger.info("Shutting down %s...", settings.APP_NAME)
    if worker_task is not None:
        logger.info("Stopping in-process ingestion worker...")
        worker_stop_event.set()
        worker_task.cancel()
        try:
            await asyncio.wait_for(worker_task, timeout=5.0)
        except (TimeoutError, asyncio.CancelledError, Exception):
            pass
        logger.info("In-process ingestion worker stopped.")

    if vector_store is not None:
        await vector_store.close()
        logger.info("Closed Qdrant client connection.")

    if engine is not None:
        await engine.dispose()
        logger.info("Disposed PostgreSQL connection pool.")


def create_app(settings: Settings | None = None) -> FastAPI:
    """FastAPI application factory."""
    resolved_settings = settings or get_settings()

    app = FastAPI(
        title=resolved_settings.APP_NAME,
        version=resolved_settings.APP_VERSION,
        description="Universal, API-first Retrieval-Augmented Generation (RAG) platform.",
        docs_url="/docs" if not resolved_settings.is_production else None,
        redoc_url="/redoc" if not resolved_settings.is_production else None,
        lifespan=lifespan,
    )

    # Attach settings to application state
    app.state.settings = resolved_settings

    # Middlewares: Request Correlation ID, Rate Limiting, and CORS
    from universal_rag.api.middleware import CorrelationIdMiddleware, InMemoryRateLimiterMiddleware

    app.add_middleware(CorrelationIdMiddleware)
    app.add_middleware(InMemoryRateLimiterMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.ALLOWED_CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Centralized exception handling
    register_exception_handlers(app)

    # Root information endpoint
    @app.get("/", tags=["System"])
    async def root_info() -> dict[str, str]:
        """Root service-information endpoint."""
        return {
            "name": resolved_settings.APP_NAME,
            "version": resolved_settings.APP_VERSION,
            "status": "operational",
            "docs": "/docs" if not resolved_settings.is_production else "disabled in production",
            "api_v1": resolved_settings.API_V1_PREFIX,
        }

    # Top-level health endpoints (e.g. /health, /health/live, /health/ready)
    app.include_router(root_health_router)

    # Versioned API routes under /api/v1
    app.include_router(api_v1_router, prefix=resolved_settings.API_V1_PREFIX)

    return app


# Default ASGI application instance for uvicorn
app = create_app()
