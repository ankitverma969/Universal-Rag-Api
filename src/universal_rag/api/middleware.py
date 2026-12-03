"""Application middlewares for request tracing and rate limiting."""

import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from typing import Any, cast

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Ensure every HTTP request has an X-Request-ID correlation header."""

    async def dispatch(self, request: Request, call_next: Callable[[Request], Any]) -> Response:
        request_id = request.headers.get("X-Request-ID")
        if not request_id:
            request_id = str(uuid.uuid4())

        request.state.request_id = request_id
        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


class InMemoryRateLimiterMiddleware(BaseHTTPMiddleware):
    """In-memory sliding window rate limiter per client IP or API key."""

    def __init__(self, app: Any) -> None:
        super().__init__(app)
        self._requests: dict[str, list[float]] = defaultdict(list)
        self._last_cleanup = time.time()

    async def dispatch(self, request: Request, call_next: Callable[[Request], Any]) -> Response:
        settings = getattr(request.app.state, "settings", None)
        if not settings or not getattr(settings, "RATE_LIMIT_ENABLED", True):
            return cast(Response, await call_next(request))

        # Do not rate-limit health, docs, or testing runs
        if getattr(settings, "is_testing", False):
            return cast(Response, await call_next(request))

        path = request.url.path
        if (
            path in ("/", "/docs", "/openapi.json", "/redoc")
            or path.startswith("/health")
            or path.startswith(f"{settings.API_V1_PREFIX}/health")
        ):
            return cast(Response, await call_next(request))

        # Identify client by API Key or client host IP
        api_key = (
            request.headers.get("X-API-Key")
            or request.headers.get("X-Admin-Key")
            or (request.client.host if request.client else "unknown_client")
        )

        now = time.time()
        window = 60.0
        limit = getattr(settings, "RATE_LIMIT_PER_MINUTE", 120)

        # Periodic cleanup of timestamps older than 60s
        if now - self._last_cleanup > 60:
            for key in list(self._requests.keys()):
                self._requests[key] = [t for t in self._requests[key] if now - t < window]
                if not self._requests[key]:
                    del self._requests[key]
            self._last_cleanup = now

        # Filter caller's timestamps
        timestamps = [t for t in self._requests[api_key] if now - t < window]
        if len(timestamps) >= limit:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded. Please try again later."},
                headers={"Retry-After": "60"},
            )

        timestamps.append(now)
        self._requests[api_key] = timestamps

        return cast(Response, await call_next(request))
