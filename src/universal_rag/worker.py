"""Standalone background ingestion worker daemon process.

Run directly via:
    python -m universal_rag.worker
"""

import asyncio
import logging
import signal
import sys
from typing import Any

from universal_rag.config import get_settings
from universal_rag.db.session import create_engine, create_session_factory
from universal_rag.services.embeddings.local import LocalEmbeddingService
from universal_rag.services.storage.local import LocalStorage
from universal_rag.services.worker import IngestionWorker
from universal_rag.vectorstore.qdrant import QdrantVectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("universal_rag.worker_daemon")


async def run_worker() -> None:
    """Initialize worker dependencies, start polling daemon loop, and manage graceful shutdown."""
    settings = get_settings()
    logger.info("Initializing universal_rag ingestion worker daemon...")

    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    storage = LocalStorage(settings.STORAGE_LOCAL_DIR)

    vector_store = QdrantVectorStore(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
        timeout=settings.QDRANT_TIMEOUT_SECONDS,
    )

    embedding_service = LocalEmbeddingService(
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

    worker = IngestionWorker(
        session_factory=session_factory,
        storage=storage,
        vector_store=vector_store,
        embedding_service=embedding_service,
        settings=settings,
    )

    stop_event = asyncio.Event()

    def handle_signal(*_args: Any) -> None:
        logger.info("Received termination signal. Requesting worker stop...")
        stop_event.set()

    # Register OS signals for graceful shutdown
    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGINT, handle_signal)
        loop.add_signal_handler(signal.SIGTERM, handle_signal)
    except NotImplementedError:
        # On Windows, add_signal_handler is not fully implemented in ProactorEventLoop; fallback to signal.signal
        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

    logger.info(
        "Ingestion worker daemon started. Polling every %.1fs (lease=%ds, max_retries=%d)",
        settings.WORKER_POLL_INTERVAL_SECONDS,
        settings.JOB_LEASE_SECONDS,
        settings.MAX_JOB_RETRIES,
    )

    try:
        await worker.run_worker_loop(
            stop_event=stop_event,
            poll_interval_seconds=settings.WORKER_POLL_INTERVAL_SECONDS,
        )
    finally:
        logger.info("Shutting down worker daemon resources...")
        await vector_store.close()
        await engine.dispose()
        logger.info("Worker daemon terminated cleanly.")


def main() -> None:
    """Main CLI entrypoint."""
    try:
        asyncio.run(run_worker())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Worker daemon process exited.")


if __name__ == "__main__":
    main()
