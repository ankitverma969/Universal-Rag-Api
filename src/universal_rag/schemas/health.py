"""Health and operational status schemas."""

from typing import Literal

from pydantic import BaseModel, Field


class ServiceComponentHealth(BaseModel):
    """Health status of an individual subsystem."""

    status: Literal["healthy", "degraded", "unhealthy", "not_configured"]
    latency_ms: float | None = None
    details: str | None = None


class HealthResponse(BaseModel):
    """Comprehensive system health response."""

    status: Literal["healthy", "degraded", "unhealthy"]
    version: str
    environment: str
    timestamp: str
    components: dict[str, ServiceComponentHealth] = Field(default_factory=dict)
