# Universal RAG API — Production Operational Runbooks

This document contains standard operating procedures (SOPs) and runbooks for operating, deploying, maintaining, and recovering the Universal RAG API in staging and production environments.

---

## Runbook 1: Service Startup & Initialization

### Deployment Modes
1. **Containerized Production (Docker Compose):**
   ```bash
   docker compose up -d
   ```
   Verifies PostgreSQL readiness via internal healthchecks before starting `universal-rag-api` and `universal-rag-worker`.

2. **Local Development (Bare-metal Virtual Environment):**
   ```bash
   # In .venv on Windows / Linux
   python -m uvicorn universal_rag.main:app --host 0.0.0.0 --port 8000
   ```

3. **Background Worker Daemon:**
   ```bash
   python -m universal_rag.worker
   ```

### Verification
```bash
curl -f http://localhost:8000/health/live
curl -f http://localhost:8000/health/ready
```

---

## Runbook 2: Database Migrations Execution & Verification

### Safety Pre-condition
Never execute migrations against production or non-disposable environments without a tested snapshot.

### Commands
1. **Inspect Migration History:**
   ```bash
   alembic current
   alembic history --verbose
   ```

2. **Execute Forward Migrations:**
   ```bash
   alembic upgrade head
   ```

3. **Verify Database Schema:**
   Ensure `alembic_version` points to the latest revision (e.g. `0003_safe_replacement_and_consumer_keys`).

---

## Runbook 3: Database Backup & Disaster Recovery

### Backup Procedure (PostgreSQL 16)
```bash
# Set connection parameters safely via environment
export PGPASSWORD="<db-password>"
pg_dump -h <host> -p <port> -U <user> -d <dbname> --format=c --file=universal_rag_backup_$(date +%Y%m%d_%H%M%S).dump
```

### Restore Procedure
```bash
# Create fresh target database or restore onto clean schema
createdb -h <host> -p <port> -U <user> universal_rag_restored
pg_restore -h <host> -p <port> -U <user> -d universal_rag_restored --clean --if-exists universal_rag_backup_<timestamp>.dump
```

### Verification
Verify row counts across tables:
```sql
SELECT count(*) FROM knowledge_bases;
SELECT count(*) FROM datasets;
SELECT count(*) FROM documents;
SELECT count(*) FROM ingestion_jobs;
SELECT count(*) FROM consumer_api_keys;
```

---

## Runbook 4: Model Cache Pre-warming & Weight Ingestion

The Universal RAG API uses local compute with Hugging Face transformers. Model weights should be cached in persistent volumes to prevent cold-start download delays.

### Models Required
- Embedding: `Qwen/Qwen3-Embedding-0.6B` (1024-dimensional)
- Reranking: `Qwen/Qwen3-Reranker-0.6B` (CausalLM Cross-Encoder)

### Pre-download Script
```bash
python -c "
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
import os

models = ['Qwen/Qwen3-Embedding-0.6B', 'Qwen/Qwen3-Reranker-0.6B']
for m in models:
    print(f'Downloading {m}...')
    AutoTokenizer.from_pretrained(m)
AutoModel.from_pretrained('Qwen/Qwen3-Embedding-0.6B')
AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-Reranker-0.6B')
print('Pre-warming completed.')
"
```

### Volume Mounting
Ensure `HF_HOME` is set to `/home/appuser/.cache/huggingface` and mounted to persistent storage in Docker Compose.

---

## Runbook 5: Tenant & Knowledge Base Provisioning

### Create Knowledge Base
```bash
curl -X POST http://localhost:8000/api/v1/knowledge-bases/ \
  -H "X-Admin-Key: <ADMIN_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Acme Corp Knowledge",
    "description": "Tenant-isolated knowledge base",
    "chunk_size": 512,
    "chunk_overlap": 64
  }'
```

### Attach Dataset
```bash
curl -X POST http://localhost:8000/api/v1/knowledge-bases/<KB_ID>/datasets \
  -H "X-Admin-Key: <ADMIN_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "HR Policies",
    "description": "Employee policy documents"
  }'
```

---

## Runbook 6: Consumer API Key Management & Scope Governance

### Issue Key with Restricted Scopes
```bash
curl -X POST http://localhost:8000/api/v1/api-keys/ \
  -H "X-Admin-Key: <ADMIN_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "HR Portal Client Key",
    "knowledge_base_id": "<KB_ID>",
    "scopes": ["query:read"]
  }'
```
*Note:* The plain-text API key is returned exactly once in the response. Store it securely in a secrets manager. The database stores only the SHA-256 digest.

### Revoke or Deactivate Key
```bash
curl -X PATCH http://localhost:8000/api/v1/api-keys/<KEY_ID> \
  -H "X-Admin-Key: <ADMIN_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"is_active": false}'
```

---

## Runbook 7: Document Ingestion Pipeline & Stuck Job Remediation

### Upload Document
```bash
curl -X POST http://localhost:8000/api/v1/knowledge-bases/<KB_ID>/datasets/<DATASET_ID>/documents/upload \
  -H "X-Admin-Key: <ADMIN_API_KEY>" \
  -F "file=@leave_policy.pdf"
```

### Check Ingestion Status
```bash
curl -X GET http://localhost:8000/api/v1/ingestion/jobs/<JOB_ID> \
  -H "X-Admin-Key: <ADMIN_API_KEY>"
```

### Stuck Job Remediation
If worker crashes or network timeouts cause jobs to stay in `processing` beyond the threshold (default: 300s):
```bash
curl -X POST http://localhost:8000/api/v1/ingestion/recover?batch_size=20 \
  -H "X-Admin-Key: <ADMIN_API_KEY>"
```
This resets orphaned jobs to `pending` with incremented retry counts. If `retry_count >= max_retries`, jobs are marked `failed` with diagnostic logs.

---

## Runbook 8: High-Concurrency Traffic Scaling & Rate Limiting Tuning

### Rate Limiting Configuration
In `.env` or environment variables:
- `RATE_LIMIT_ENABLED=true`
- `RATE_LIMIT_PER_MINUTE=120` (default: 120 req/min per API key/IP)

### Response on Throttle
Clients exceeding limits receive HTTP 429:
```json
{
  "detail": "Rate limit exceeded. Please try again later."
}
```
Header: `Retry-After: 60`.

### Horizontal Scaling
FastAPI workers run with non-blocking model execution (`asyncio.to_thread`). Scale container replicas behind an Nginx or Envoy load balancer with sticky sessions or round-robin routing.

---

## Runbook 9: Qdrant Cloud Vector Store Maintenance & Index Optimization

### Payload Indexing
Verify indexed fields in Qdrant collection:
- `tenant_id` (keyword)
- `knowledge_base_id` (keyword)
- `dataset_id` (keyword)
- `document_id` (keyword)

### Dimensionality Guard
Ensure vector dimension matches `LOCAL_EMBEDDING_DIMENSION=1024` with `Distance.COSINE`.

### Health & Connectivity
```bash
curl -f -H "api-key: <QDRANT_API_KEY>" <QDRANT_URL>/collections
```

---

## Runbook 10: Secret Rotation

### Rotate `ADMIN_API_KEY`
1. Generate new 32-character secret (`openssl rand -hex 16`).
2. Update `ADMIN_API_KEY` in environment.
3. Reload FastAPI process with zero-downtime rolling restart.

### Rotate `SECRET_KEY` (JWT)
1. Generate new 64-character secret.
2. Update `SECRET_KEY`.
3. Note: Existing active JWT bearer tokens will be invalidated; clients must re-authenticate.

### Rotate Database / Qdrant Credentials
Update `DATABASE_URL` or `QDRANT_API_KEY` and restart application containers. Sanitized logging ensures old and new secrets are never printed to stdout.

---

## Runbook 11: Production Observability, Health Probes & Alert Triage

### Health Probes
- **Liveness Probe:** `GET /health/live`
  - Returns: HTTP 200 `{"status": "alive"}`
  - Used by Kubernetes/Docker for process restart decisions.
- **Readiness Probe:** `GET /health/ready`
  - Returns: HTTP 200 when PostgreSQL and Qdrant are responsive; HTTP 503 if any core dependency fails.
  - Used by Kubernetes/Load Balancers to divert traffic away from degraded pods.
- **Detailed System Health:** `GET /health`
  - Returns latency breakdown for database and vector store components.

### Request Tracing (`X-Request-ID`)
All requests and responses include the `X-Request-ID` header. Structured JSON logs in production include `timestamp`, `level`, `module`, and error stack traces.

---

## Runbook 12: Graceful Shutdown & Emergency Rollback Procedures

### Graceful Termination
The application listens for `SIGTERM`:
1. Stop accepting new requests on uvicorn.
2. Signal in-process worker task to complete current batch.
3. Close Qdrant HTTP client sessions.
4. Drain and dispose SQLAlchemy engine pool.
5. Exit cleanly with returncode 0 within 5 seconds.

### Emergency Rollback
If a deployment fails:
1. Revert container image tag to previous stable build:
   ```bash
   docker compose down
   docker compose up -d universal-rag-api:<previous_tag>
   ```
2. If database schema was upgraded, roll back Alembic revision:
   ```bash
   alembic downgrade -1
   ```
3. Run readiness check to confirm operational status:
   ```bash
   curl -f http://localhost:8000/health/ready
   ```

