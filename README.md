# Universal RAG API

Universal, API-first Retrieval-Augmented Generation (RAG) platform.

Universal RAG API is a reusable **ingestion and retrieval API** that allows client applications, external chatbots, and LLM services to upload documents, organize them into knowledge bases and datasets, and query relevant text chunks with source metadata.

> **Important:** This service is strictly an ingestion and retrieval engine. It does **not** generate chatbot answers, does **not** call cloud LLM APIs, and does **not** manage chatbot conversation histories or system prompts. External applications consume the retrieved context and query their own LLMs.

---

## Architectural Baseline

- **API Framework:** [FastAPI](https://fastapi.tiangolo.com/) with asynchronous ASGI lifespan and REST versioning under `/api/v1`.
- **Relational & Transactional Database:** **PostgreSQL** (via `asyncpg` and `SQLAlchemy 2.0` async sessionmaker). Responsible for knowledge bases, datasets, document metadata, processing status, and audit logs.
- **Vector Database:** **Qdrant Cloud** (via `qdrant-client`). Responsible for vector embeddings, payload filtering, and similarity search.
- **Local Embedding Inference:** Host compute (CPU/CUDA) using `Qwen/Qwen3-Embedding-0.6B` (1024 dimensions) with asymmetric query prefixing and MRL support. No third-party cloud embedding APIs.
- **Data Consistency Model:** PostgreSQL and Qdrant operate without distributed transactions. Ingestion and lifecycle workflows are idempotent, support compensating cleanup on failure, and enforce safe deletion policies.
- **Configuration Management:** Validated environment variables via `pydantic-settings` with credential masking in logs and health checks.
- **Quality & Testing:** `pytest` + `pytest-asyncio` for deterministic offline testing (62 automated tests), `ruff` for linting and formatting, and `mypy` for strict type validation.

---

## Domain Hierarchy

```
KnowledgeBase (Top-level container, maps to dedicated Qdrant collection)
 └── Datasets (Logical groupings within a Knowledge Base)
      └── Documents (Original uploaded files and source records)
           └── Chunks & Vectors (Stored in Qdrant with payload metadata)
```

---

## Project Structure

```
universal-rag-api/
├── .env.example              # Baseline environment configuration template
├── .gitignore                 # Python & Windows gitignore
├── alembic.ini                # Database migration configuration
├── pyproject.toml             # Project metadata, tools & dependency definitions
├── requirements.txt           # Production runtime dependencies
├── requirements-dev.txt       # Development and testing dependencies
├── README.md                  # Project documentation
├── docs/
│   └── architecture.md        # Detailed architecture, consistency model & roadmap
├── migrations/
│   ├── env.py                 # Async Alembic migration runner
│   ├── script.py.mako         # Migration script template
│   └── versions/              # Migration revision scripts
│       └── 0001_initial_schema.py
├── src/
│   └── universal_rag/
│       ├── __init__.py
│       ├── main.py            # FastAPI application factory & lifespan
│       ├── config.py          # Pydantic Settings layer with validation & masking
│       ├── logging.py         # Structured JSON logging
│       ├── api/               # API routes, dependencies & v1 aggregator
│       │   ├── deps.py        # Dependency injection (DB session, vector store, settings)
│       │   ├── router.py      # Aggregated v1 router
│       │   └── v1/
│       │       ├── auth.py            # Administrative access & OTP endpoints
│       │       ├── datasets.py        # Dataset management within Knowledge Bases
│       │       ├── documents.py       # Document upload & metadata
│       │       ├── health.py          # Liveness and bounded-timeout readiness probes
│       │       ├── ingestion.py       # Background job status & web crawler endpoints
│       │       ├── knowledge_bases.py # Top-level Knowledge Base CRUD endpoints
│       │       └── query.py           # Retrieval API for external consumers
│       ├── core/              # Security and domain errors
│       │   ├── errors.py      # Domain exceptions and exception handlers
│       │   └── security.py    # Password hashing, JWT & OTP utilities
│       ├── db/                # PostgreSQL persistence layer
│       │   ├── base.py        # DeclarativeBase, UUIDMixin, TimestampMixin, IdentifiableBase
│       │   ├── session.py     # Async engine, session factory, health check with sanitization
│       │   ├── models/        # SQLAlchemy models (KnowledgeBase, Dataset, Document, etc.)
│       │   └── repositories/  # Repository pattern (KnowledgeBaseRepository, etc.)
│       ├── vectorstore/       # Vector store interface & Qdrant implementation
│       │   ├── base.py        # BaseVectorStore abstract interface & VectorPoint
│       │   └── qdrant.py      # QdrantVectorStore with payload filtering & collection management
│       ├── services/          # Business logic and service interfaces
│       │   ├── chunking/      # Text chunker interfaces
│       │   ├── crawler/       # Web crawler interfaces
│       │   ├── embeddings/    # Local embedding provider contracts & LocalEmbeddingService
│       │   ├── ingestion.py   # Ingestion orchestrator interface
│       │   ├── parsing/       # Document parser interfaces
│       │   └── retrieval/     # Retrieval & neural reranking interfaces
│       └── schemas/           # Pydantic DTOs for requests and responses
└── tests/                     # Deterministic test suite (39 automated tests)
    ├── conftest.py            # Pytest fixtures and mock client
    ├── test_app_startup.py    # Startup, root route, error handler tests
    ├── test_config.py         # Settings validation & secret masking tests
    ├── test_database_models.py# Data models, constraints, and session lifecycle tests
    ├── test_embeddings.py     # Local embedding service & asymmetric query formatting tests
    ├── test_health.py         # Health, liveness, and readiness degradation tests
    └── test_vectorstore.py    # Qdrant adapter operations, payload formatting & sanitization tests
```

---

## Getting Started on Windows PowerShell

### 1. Prerequisites
- **Python 3.11+** installed (verified with Python 3.11.9).
- PowerShell terminal in repository root (`E:\Universal-Rag-Api`).

### 2. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -e .[dev]
```

### 4. Configure Environment Variables
Copy the baseline template and update parameters:
```powershell
Copy-Item .env.example .env
```

### 5. Run the Local Development Server
```powershell
uvicorn universal_rag.main:app --reload --host 0.0.0.0 --port 8000
```
- Interactive API Docs (Swagger UI): [http://localhost:8000/docs](http://localhost:8000/docs)
- Liveness Probe: [http://localhost:8000/health/live](http://localhost:8000/health/live)
- Readiness Probe: [http://localhost:8000/health/ready](http://localhost:8000/health/ready)
- Detailed Health: [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health)

---

## Verification & Code Quality

Run the test suite and quality gates from PowerShell:

```powershell
# Run deterministic tests (39 tests)
.\.venv\Scripts\pytest.exe -v

# Run linter
.\.venv\Scripts\ruff.exe check .

# Check code formatting
.\.venv\Scripts\ruff.exe format --check .

# Run static type checker
.\.venv\Scripts\mypy.exe src tests
```