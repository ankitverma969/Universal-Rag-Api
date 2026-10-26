"""Universal RAG API Application Factory and Lifespan."""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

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
        mock_mode=settings.is_testing,
    )

    yield

    # Clean shutdown
    logger.info("Shutting down %s...", settings.APP_NAME)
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

    # CORS Middleware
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
