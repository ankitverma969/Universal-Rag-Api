"""Tests for production middlewares: correlation ID tracing, rate limiting, and health aliases."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from universal_rag.api.middleware import CorrelationIdMiddleware, InMemoryRateLimiterMiddleware
from universal_rag.config import Settings


def create_test_app(rate_limit_per_minute: int = 5, rate_limit_enabled: bool = True) -> FastAPI:
    """Build isolated FastAPI test app with production middlewares."""
    app = FastAPI()
    settings = Settings(
        ENVIRONMENT="production",
        SECRET_KEY="test-production-secret-key-that-is-at-least-32chars",
        ADMIN_API_KEY="test-production-admin-api-key-32chars",
        RATE_LIMIT_ENABLED=rate_limit_enabled,
        RATE_LIMIT_PER_MINUTE=rate_limit_per_minute,
    )
    app.state.settings = settings

    app.add_middleware(CorrelationIdMiddleware)
    app.add_middleware(InMemoryRateLimiterMiddleware)

    @app.get("/health/live")
    async def live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/liveness")
    async def liveness() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/api/v1/resource")
    async def resource(request: Request) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse({"message": "success", "request_id": req_id})

    return app


def test_correlation_id_generated_when_missing() -> None:
    app = create_test_app()
    client = TestClient(app)

    res = client.get("/api/v1/resource")
    assert res.status_code == 200
    assert "X-Request-ID" in res.headers
    assert len(res.headers["X-Request-ID"]) > 10
    assert res.json()["request_id"] == res.headers["X-Request-ID"]


def test_correlation_id_preserved_when_provided() -> None:
    app = create_test_app()
    client = TestClient(app)

    custom_id = "custom-trace-uuid-12345"
    res = client.get("/api/v1/resource", headers={"X-Request-ID": custom_id})
    assert res.status_code == 200
    assert res.headers["X-Request-ID"] == custom_id
    assert res.json()["request_id"] == custom_id


def test_rate_limiter_throttles_after_threshold() -> None:
    # App configured with limit of 3 requests per minute
    app = create_test_app(rate_limit_per_minute=3, rate_limit_enabled=True)
    client = TestClient(app)

    headers = {"X-API-Key": "test-client-key-1"}

    # 3 requests allowed
    for _ in range(3):
        res = client.get("/api/v1/resource", headers=headers)
        assert res.status_code == 200

    # 4th request must be throttled
    throttled_res = client.get("/api/v1/resource", headers=headers)
    assert throttled_res.status_code == 429
    assert throttled_res.headers.get("Retry-After") == "60"
    assert "Rate limit exceeded" in throttled_res.json()["detail"]

    # Different client key is not affected (per-key isolation)
    other_client_res = client.get("/api/v1/resource", headers={"X-API-Key": "test-client-key-2"})
    assert other_client_res.status_code == 200


def test_health_endpoints_exempt_from_rate_limiting() -> None:
    app = create_test_app(rate_limit_per_minute=2, rate_limit_enabled=True)
    client = TestClient(app)

    # Calling health 10 times does not get throttled
    for _ in range(10):
        res = client.get("/health/live")
        assert res.status_code == 200
        assert res.json()["status"] == "alive"

        res_alias = client.get("/health/liveness")
        assert res_alias.status_code == 200
