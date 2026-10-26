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
# Run full test suite (95 tests)
.\.venv\Scripts\pytest.exe -v

# Run linter
.\.venv\Scripts\ruff.exe check .

# Check code formatting
.\.venv\Scripts\ruff.exe format --check .

# Run static type checker
.\.venv\Scripts\mypy.exe src tests
```

---

## Phase 3: Document Ingestion Pipeline

### 1. Document Upload Endpoint
- **URL:** `POST /api/v1/knowledge-bases/{knowledge_base_id}/datasets/{dataset_id}/documents/upload`
- **Method:** `POST` (multipart/form-data with file field `file`)
- **Authentication:** Admin Bearer JWT or `X-API-Key: <ADMIN_API_KEY>`
- **Response:** `202 Accepted` returning `document_id`, `job_id`, `status: "queued"`, and safe metadata.
- **Async Execution:** Returns immediately; background task or worker claims and processes the ingestion job asynchronously.

### 2. Supported Formats & Size Limits
- **Formats:** PDF (`.pdf`), DOCX (`.docx`), TXT (`.txt`), Markdown (`.md`, `.markdown`).
- **File Validation:**
  - Content size enforced in 64KB bounded streaming chunks up to `MAX_UPLOAD_SIZE_BYTES` (default: 50MB).
  - Magic byte inspection prevents file spoofing (verifies `%PDF-`, PK zip headers for DOCX, null byte binary rejection for text/markdown).
  - Empty files and unreadable streams are rejected with `422 Unprocessable Content`.
  - Scanned PDFs requiring OCR are rejected with clear actionable messaging (`OCR is not configured in this pipeline`).

### 3. Durable Storage Backend
- Configured via `STORAGE_BACKEND=local` and `STORAGE_LOCAL_DIR=./data/uploads`.
- Streamed in 64KB bounded chunks to disk with SHA-256 checksum calculation.
- Paths use sanitized filenames under `{dataset_id}/{safe_filename}` preventing path traversal.
- **Production Note:** When running in containerized environments (Docker, Kubernetes), `STORAGE_LOCAL_DIR` must be mounted on a persistent volume. Ephemeral container filesystems will lose raw documents across pod restarts.

### 4. Background Ingestion Worker
- **Atomic Claims:** Atomic SQL `UPDATE ... WHERE id = :job_id AND status = 'queued' RETURNING ...` guarantees single-worker execution.
- **Workflow:** `queued -> running -> (parse -> chunk -> embed -> upsert) -> indexed` (or `failed`).
- **Deterministic Vectors:** Qdrant point IDs are generated via UUID5 namespace hashes (`{kb_id}:{dataset_id}:{doc_id}:{chunk_index}`), guaranteeing complete idempotency and avoiding duplicate points on retries.
- **Compensating Rollback:** If vector upsert or database persistence fails, all indexed points for the document are purged from Qdrant, the job is marked `failed`, and safe sanitized error details are recorded.

### 5. Chunking Strategy & Semantics
- **Character-Based:** `DEFAULT_CHUNK_SIZE=500` and `DEFAULT_CHUNK_OVERLAP=50` represent **character counts**, not tokens.
- **Linguistic Awareness:** Splits on paragraph (`\n\n`) and sentence (`.`, `!`, `?`, `\n`) boundaries before applying hard character cuts.
- **Unicode Support:** Safely handles Devanagari (Hindi), Hinglish, and multi-byte Unicode without splitting surrogate pairs or characters.

### 6. Local Embedding Inference (`Qwen/Qwen3-Embedding-0.6B`)
- **Device:** CPU or CUDA (`LOCAL_EMBEDDING_DEVICE=cpu` or `cuda`).
- **Dimensions:** Native 1024-dimensional vectors, L2 normalized.
- **Lifecycle:** Loaded once onto the FastAPI ASGI lifespan `app.state.embedding_service`; unloaded cleanly on shutdown.
- **Weight Setup:** To run real weights offline, place weights in `LOCAL_EMBEDDING_CACHE_DIR` or let HuggingFace cache download them once. In unit tests, mocks are used so tests run deterministically with zero internet access.

### 7. Document Management & Status Inspection Endpoints
- `GET /api/v1/knowledge-bases/{kb_id}/datasets/{dataset_id}/documents` — Paginated list of documents with counts and statuses.
- `GET /api/v1/knowledge-bases/{kb_id}/datasets/{dataset_id}/documents/{document_id}` — Document details.
- `GET /api/v1/knowledge-bases/{kb_id}/datasets/{dataset_id}/documents/{document_id}/status` — Current processing status, chunk count, error details.
- `DELETE /api/v1/knowledge-bases/{kb_id}/datasets/{dataset_id}/documents/{document_id}` — Deletes document record, cleans up raw storage file, and purges points from Qdrant.
- `GET /api/v1/ingestion/jobs/{job_id}` — Ingestion job status, progress percentage, chunk counts, and safe error details.