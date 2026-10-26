# Universal RAG API: Architecture and Design Baseline

## 1. System Overview & Core Purpose

**Universal RAG API** is a reusable **RAG ingestion and retrieval API**, designed strictly to serve external chatbots, applications, and LLM systems.

**It is NOT a chatbot and NOT an LLM answer-generation application.**
External consumers independently manage their own prompts, conversation histories, and LLMs. Universal RAG API is solely responsible for:

1. Accepting documents for ingestion.
2. Parsing, cleaning, and chunking document content.
3. Generating document embeddings **locally** on host compute.
4. Storing document chunks and vector embeddings in **Qdrant Cloud**.
5. Storing knowledge-base, dataset, document, ingestion-job, and audit metadata in **PostgreSQL**.
6. Accepting raw-text queries through a retrieval API.
7. Generating query embeddings **locally** at request time.
8. Searching the relevant knowledge base in Qdrant and returning matching chunks, relevance scores, and source metadata.

```
       +-------------------------------------------------------+
       |   Consuming Application (External Chatbot / Service)  |
       |     - Manages its own system prompts & history        |
       |     - Calls its own LLM for answer generation         |
       +---------------------------+---------------------------+
                                   |
                 HTTP REST: /api/v1/retrieval (raw query)
                                   |
                                   v
+-------------------------------------------------------------------------+
|                        Universal RAG API Gateway                        |
|                                                                         |
|  - Request Validation (Pydantic v2)  - Auth & Admin OTP Guard           |
|  - Structured Logging & Tracing     - Centralized Error Handling        |
+-------------------+-----------------------------+-----------------------+
                    |                             |
                    v                             v
+-------------------------------+  +------------------------------------+
|  Metadata & Transactional     |  |     Vector & Retrieval Engine      |
|          (PostgreSQL)         |  |          (Qdrant Cloud)            |
|                               |  |                                    |
| - Knowledge Bases (Root)      |  | - Dedicated KB Vector Collections  |
| - Datasets (Logical Groupings)|  | - Dense Vector Embeddings (384d)   |
| - Document Records & States   |  | - Payload Filtering (dataset_id,   |
| - Ingestion Jobs & Audit Trail|  |   document_id, chunk_index)        |
+-------------------------------+  +------------------------------------+
                    ^                             ^
                    |                             |
                    +--------------+--------------+
                                   |
                   +---------------+---------------+
                   |   Local Inference & Ingestion |
                   |                               |
                   | - Document Parsers (PDF, etc.)|
                   | - Context Chunker             |
                   | - Local Embedding Model       |
                   |   (BAAI/bge-small-en-v1.5)    |
                   | - Ingestion Pipeline          |
                   +-------------------------------+
```

---

## 2. Technology Choices & Rationale

| Layer | Technology | Rationale |
| :--- | :--- | :--- |
| **Runtime & Language** | Python 3.11+ | High performance, first-class async runtime, broad ecosystem support for local machine learning runtimes. |
| **Web API Framework** | FastAPI | High-throughput asynchronous ASGI framework with automated OpenAPI 3.1 generation and native Pydantic v2 validation. |
| **Relational Database** | PostgreSQL (asyncpg + SQLAlchemy 2.0) | Acid-compliant transactional store for relational data, knowledge bases, datasets, documents, job statuses, and audit trails. |
| **Vector Database** | Qdrant Cloud (`qdrant-client`) | Dedicated vector search engine supporting high-scale cosine distance search, payload indexing, and metadata filtering. |
| **Embedding Generation** | Local Host Compute (CPU/CUDA) | Privacy, determinism, zero API latency/costs; models such as `BAAI/bge-small-en-v1.5` (384d) with asymmetric query prefixing. |
| **Settings & Config** | `pydantic-settings` | Strict environment variable typing, startup validation, credential masking in logs/diagnostics. |
| **Testing & Quality** | `pytest`, `pytest-asyncio`, `ruff`, `mypy` | Strict static typing, lightning-fast formatting, and deterministic asynchronous test fixtures. |

---

## 3. Domain Hierarchy and Ownership Model

```
KnowledgeBase (Root Collection)
 └── Datasets (1-to-many, logical groupings)
      └── Documents (1-to-many, original source files)
           └── Chunks & Vectors (indexed in Qdrant with payload metadata)
```

1. **KnowledgeBase (`knowledge_bases` table):**
   - Independently addressable top-level collection of knowledge.
   - Maps 1:1 to a dedicated Qdrant collection (e.g. `kb_{slug}`).
   - Binds the embedding model ID (`BAAI/bge-small-en-v1.5`) and vector dimensionality (384).
2. **Dataset (`datasets` table):**
   - Logical grouping within a Knowledge Base (e.g., "Q3 Financials", "Employee Handbook").
   - Unique slug scoped to `knowledge_base_id` (`uq_dataset_kb_slug`).
   - Vectors in Qdrant contain `dataset_id` in payload for selective query filtering.
3. **Document (`documents` table):**
   - File record tracking original filename, MIME type, file size, processing status (`pending`, `processing`, `indexed`, `failed`), and chunk counts.
   - **Important:** Raw document text bodies are NOT stored in PostgreSQL to avoid database bloat; chunks and vectors reside in Qdrant.
4. **IngestionJob (`ingestion_jobs` table):**
   - Tracks asynchronous background ingestion tasks with status (`queued`, `running`, `completed`, `failed`), chunk counters, and safe error details.

---

## 4. Database Lifecycle & Non-Atomic Consistency

PostgreSQL and Qdrant Cloud operate on distinct infrastructure planes and **cannot participate in a single atomic ACID transaction**. A naive commit pattern risks orphaned vectors or phantom document records.

The system enforces a **two-phase, idempotent ingestion workflow**:

```
[Upload Document]
       │
       ▼
[1. PostgreSQL] Insert document record with status='pending', chunk_count=0
       │
       ▼
[2. Background Job] Extract text, chunk text, generate vector embeddings locally
       │
       ▼
[3. Qdrant Cloud] Upsert vector points idempotently (Point ID = deterministic UUID)
       │
       ├─► Success: [4. PostgreSQL] Update document status='indexed', chunk_count=N
       │
       └─► Failure: [4. Cleanup] Delete uploaded points from Qdrant by document_id payload filter
                                 Update PostgreSQL document status='failed' with sanitized error
```

---

## 5. Local Embedding Architecture

- **Local Inference:** Dense embeddings are produced on host compute using models such as `BAAI/bge-small-en-v1.5` (384 dimensions).
- **Asymmetric Prefixing:** For models requiring asymmetric retrieval instructions, queries automatically receive `Represent this sentence for searching relevant passages: `, while indexed document chunks receive raw text.
- **Model Lifecycle:** The model is initialized once and kept in memory/device across requests rather than reloaded per query.
- **Dimension Validation:** Vectors are strictly validated against the declared knowledge-base dimension before storage or indexing.

---

## 6. Observability & Health Probes

1. **Liveness Probe (`GET /health/live`):**
   - Confirms HTTP process is running.
   - Zero external dependency calls; always fast.
2. **Readiness Probe (`GET /health/ready`):**
   - Evaluates PostgreSQL connection pool and Qdrant Cloud connectivity using bounded timeouts (`DB_CONNECT_TIMEOUT_SECONDS`, `QDRANT_TIMEOUT_SECONDS`).
   - Returns HTTP 200 `{"status": "ready"}` if healthy, or HTTP 503 `{"status": "not_ready"}` if degraded.
3. **Credential Sanitization:**
   - Database passwords, Qdrant API keys, and secret tokens are stripped from all error messages and diagnostics via regex sanitizers.
