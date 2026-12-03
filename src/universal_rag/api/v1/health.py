"""Health and observability endpoints."""

from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from universal_rag.api.deps import SettingsDep
from universal_rag.db.session import check_database_health
from universal_rag.schemas.health import HealthResponse, ServiceComponentHealth

router = APIRouter(prefix="/health", tags=["Health & Observability"])


@router.get("/live", summary="Liveness probe")
@router.get("/liveness", include_in_schema=False)
async def liveness() -> dict[str, str]:
    """Lightweight process liveness probe. Always returns 200 if process responds."""
    return {"status": "alive"}


@router.get("/ready", summary="Readiness probe")
@router.get("/readiness", include_in_schema=False)
async def readiness(request: Request, settings: SettingsDep) -> JSONResponse:
    """Readiness probe verifying core dependencies with bounded timeouts.

    Returns HTTP 200 if all required services are reachable, or HTTP 503 if degraded.
    """
    db_engine = getattr(request.app.state, "db_engine", None)
    vector_store = getattr(request.app.state, "vector_store", None)

    db_ok = False
    qdrant_ok = False

    # Check PostgreSQL
    if db_engine is not None:
        db_ok, _, _ = await check_database_health(
            db_engine, timeout=settings.DB_CONNECT_TIMEOUT_SECONDS
        )
    elif settings.is_testing:
        # In isolated test runs where engine is intentionally omitted, consider test ready
        db_ok = True

    # Check Qdrant Cloud
    if vector_store is not None:
        qdrant_ok, _, _ = await vector_store.health_check()
    elif settings.is_testing:
        # In isolated test runs where vector store is intentionally omitted, consider test ready
        qdrant_ok = True

    is_ready = db_ok and qdrant_ok
    status_code = status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE

    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ready" if is_ready else "not_ready",
            "postgres": "connected" if db_ok else "unreachable",
            "qdrant": "connected" if qdrant_ok else "unreachable",
        },
    )


@router.get("", response_model=HealthResponse, summary="Detailed health status")
async def health_status(request: Request, settings: SettingsDep) -> JSONResponse:
    """Detailed health status and latencies for PostgreSQL and Qdrant."""
    components: dict[str, ServiceComponentHealth] = {}
    system_status: Literal["healthy", "degraded", "unhealthy"] = "healthy"

    # PostgreSQL check
    db_engine = getattr(request.app.state, "db_engine", None)
    if db_engine is not None:
        healthy, latency, err = await check_database_health(
            db_engine, timeout=settings.DB_CONNECT_TIMEOUT_SECONDS
        )
        comp_status: Literal["healthy", "degraded", "unhealthy", "not_configured"] = (
            "healthy" if healthy else "unhealthy"
        )
        safe_pg_details = None if settings.is_production else err
        components["postgresql"] = ServiceComponentHealth(
            status=comp_status,
            latency_ms=latency,
            details=safe_pg_details,
        )
        if not healthy:
            system_status = "degraded"
    elif settings.is_testing:
        components["postgresql"] = ServiceComponentHealth(
            status="healthy",
            latency_ms=0.0,
            details="Testing mock mode",
        )
    else:
        components["postgresql"] = ServiceComponentHealth(
            status="not_configured",
            latency_ms=0.0,
            details="Engine not initialized",
        )
        system_status = "degraded"

    # Qdrant Vector Store check
    vector_store = getattr(request.app.state, "vector_store", None)
    if vector_store is not None:
        healthy, latency, err = await vector_store.health_check()
        qcomp_status: Literal["healthy", "degraded", "unhealthy", "not_configured"] = (
            "healthy" if healthy else "unhealthy"
        )
        safe_q_details = None if settings.is_production else err
        components["qdrant"] = ServiceComponentHealth(
            status=qcomp_status,
            latency_ms=latency,
            details=safe_q_details,
        )
        if not healthy:
            system_status = "degraded"
    elif settings.is_testing:
        components["qdrant"] = ServiceComponentHealth(
            status="healthy",
            latency_ms=0.0,
            details="Testing mock mode",
        )
    else:
        components["qdrant"] = ServiceComponentHealth(
            status="not_configured",
            latency_ms=0.0,
            details="Client not initialized",
        )
        system_status = "degraded"

    status_code = (
        status.HTTP_200_OK if system_status == "healthy" else status.HTTP_503_SERVICE_UNAVAILABLE
    )

    response_payload = HealthResponse(
        status=system_status,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        timestamp=datetime.now(UTC).isoformat(),
        components=components,
    )
    return JSONResponse(status_code=status_code, content=response_payload.model_dump())
