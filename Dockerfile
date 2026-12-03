# Production Dockerfile for Universal RAG API
# Multi-arch compatible, non-root user, CPU-optimized PyTorch runtime

FROM python:3.11-slim-bookworm AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root service account
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/appuser --shell /bin/bash appuser

# Set runtime environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    STORAGE_LOCAL_DIR=/app/data \
    PORT=8000

WORKDIR /app

# Install Python dependencies: CPU-only PyTorch, Hugging Face runtime, and requirements
COPY requirements.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir transformers huggingface-hub safetensors \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source, migrations, configuration
COPY pyproject.toml alembic.ini ./
COPY src/ ./src/
COPY migrations/ ./migrations/

# Install the universal-rag package
RUN pip install --no-cache-dir -e .

# Prepare directories and file permissions
RUN mkdir -p /app/data /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser

# Switch to non-root user
USER appuser

# Expose service port
EXPOSE 8000

# Container liveness health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health/live || exit 1

# Graceful termination signal
STOPSIGNAL SIGTERM

# Default entrypoint starts the FastAPI server
CMD ["uvicorn", "universal_rag.main:app", "--host", "0.0.0.0", "--port", "8000"]

