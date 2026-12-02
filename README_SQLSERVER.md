# Hybrid Vector Retrieval — SQL Server 2025 Edition

A full-stack **hybrid document retrieval** demonstration built on **Microsoft SQL Server 2025**, **FastAPI**, and **React**. It combines SQL Server **Full-Text Search (FTS)** with **exact cosine vector retrieval** and merges candidate rankings using **weighted Reciprocal Rank Fusion (RRF)**.

> **Project status (December 2026):** The SQL Server implementation, interactive dashboard, document/tag management, audit trail, and local integration tests have been exercised on the developer's machine. A clean-machine installation and standardized SciFact benchmark **have not yet been independently validated**. This branch is `feature/sqlserver-migration`; it is not necessarily the repository's default implementation.

## Features

| Area | Implementation |
| --- | --- |
| Lexical retrieval | SQL Server native Full-Text Search over document chunks |
| Dense retrieval | `VECTOR(384)` and `VECTOR_DISTANCE('cosine', …)`; **exact**, not ANN |
| Hybrid ranking | Weighted Reciprocal Rank Fusion of lexical and dense candidate lists |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| API | FastAPI endpoints for lexical, vector, and hybrid search |
| Documents | Create, list, view, update, and delete documents |
| Tags | Add, list, and remove document tags |
| Observability | Search history, summary statistics, and document audit log |
| UI | React/Vite Search, Documents, and Statistics views |
| Demo corpus | 30 version-controlled sample documents |

**Terminology matters:** SQL Server FTS is **not BM25**. The vector implementation is an **exact scan**, not HNSW, IVF, or another approximate nearest-neighbor (ANN) index. Search-history averages are development telemetry, **not** controlled performance benchmarks.

## Architecture

```text
Browser (React / Vite :5173)
            |
            | /search, /documents, /statistics (development proxy)
            v
FastAPI (:8001)
  |-- lexical retrieval ----> SQL Server CONTAINSTABLE / FTS
  |-- vector retrieval -----> MiniLM embedding + VECTOR_DISTANCE
  |-- hybrid retrieval -----> weighted RRF of candidate rankings
  |-- document/tag CRUD
  `-- statistics / history / audit
            |
            v
SQL Server 2025 (container :1433; localhost :14334)
  |-- documents / document_chunks / tags
  |-- VECTOR(384) embeddings + full-text index
  |-- views / triggers / search_history / document_audit
  `-- persistent Docker volume
```

## Repository layout

```text
backend/api/
  sqlserver_main.py                  # SQL Server FastAPI entry point
  sqlserver_pool.py                  # pyodbc connection pool
  routers/sqlserver_search.py       # /search/* routes
  routers/sqlserver_statistics.py   # /statistics/* routes
  routers/documents.py              # document CRUD
  routers/tags.py                   # document tags
  services/sqlserver_fts.py         # SQL Server FTS retrieval
  services/sqlserver_vector.py      # exact vector retrieval
  services/sqlserver_hybrid.py      # weighted RRF
  services/sqlserver_history.py     # search-history writes

database/sqlserver/
  01_schema.sql
  02_views.sql
  03_triggers.sql
  04_acceptance_test.sql            # separate acceptance test
  05_fulltext.sql

deployment/sqlserver-fts/Dockerfile
examples/sqlserver/demo_documents.json
scripts/sqlserver/                    # deployment, import, and tests
frontend/src/SQLServerApp.jsx
frontend/src/components/sqlserver/
frontend/src/sqlserverApi.js
requirements-sqlserver.txt
```

## Prerequisites

- Docker Desktop or Docker Engine with enough resources to run SQL Server 2025.
- **`linux/amd64` support**. On Apple Silicon, the SQL Server image runs under AMD64 emulation and may be slower than native x86-64.
- Python and `pip`, plus **Microsoft ODBC Driver 18 for SQL Server** installed on the host. `pip install pyodbc` alone does **not** install the ODBC driver.
- Node.js and npm for the frontend.
- A compatible SQL Server 2025 **FTS installation package** named `mssql-server-fts.deb`, obtained through an authorized distribution channel. It is **not included** in Git.

The tested local environment used image `hybrid-sqlserver2025-fts:test`, container `hybrid-sqlserver2025-fts`, port mapping `127.0.0.1:14334 -> 1433`, and named volume `hybrid_sqlserver2025_fts_data`. **Do not delete or overwrite an existing container or volume containing data.**

## Quick start (local development)

The steps below describe the intended setup based on the existing development configuration. A completely fresh install has **not** yet been end-to-end verified.

### 1. Get the project

```bash
# Clone your repository normally, then switch to the SQL Server branch.
git switch feature/sqlserver-migration
```

### 2. Build the FTS-enabled SQL Server image

Place the compatible `.deb` at `deployment/sqlserver-fts/mssql-server-fts.deb` (this binary is Git-ignored). The Dockerfile extracts the FTS components into the SQL Server 2025 image.

```bash
docker build --platform linux/amd64 \
  -t hybrid-sqlserver2025-fts:test \
  deployment/sqlserver-fts
```

> This build requires the external FTS package and may depend on the compatibility of that package with the SQL Server base image. Do not treat it as a validated one-command installer.

### 3. Create the container **only on a fresh setup**

First check whether a container already exists:

```bash
docker ps -a --filter 'name=hybrid-sqlserver2025-fts'
```

If it exists, **do not run `docker run` again**. Start the existing container if stopped: `docker start hybrid-sqlserver2025-fts`.

On a **new environment only**, set a strong SA password interactively in zsh:

```bash
read -s 'MSSQL_PASSWORD?SQL Server SA password: '
echo
export MSSQL_PASSWORD
```

Then create the volume and container:

```bash
docker volume create hybrid_sqlserver2025_fts_data

docker run -d \
  --name hybrid-sqlserver2025-fts \
  --platform linux/amd64 \
  -e ACCEPT_EULA=Y \
  -e MSSQL_SA_PASSWORD="$MSSQL_PASSWORD" \
  -p 127.0.0.1:14334:1433 \
  -v hybrid_sqlserver2025_fts_data:/var/opt/mssql \
  hybrid-sqlserver2025-fts:test
```

This is a **development-only example**, not a hardened production deployment. Passing credentials with `-e` can expose them through Docker configuration inspection to users with Docker access. The existing container's restart policy was `no`; the container must be running before a demo. The host binding is loopback-only by design.

Check status without printing secrets:

```bash
docker ps --filter 'name=hybrid-sqlserver2025-fts'
docker port hybrid-sqlserver2025-fts
```

### 4. Python and database connectivity

From the repository root:

```bash
python3 -m venv .venv-sqlserver
source .venv-sqlserver/bin/activate
python -m pip install -r requirements-sqlserver.txt

export MSSQL_SERVER='127.0.0.1,14334'
export MSSQL_DATABASE='HybridRetrieval'
export MSSQL_USER='sa'
# Also export MSSQL_PASSWORD in this same shell (see above).
```

If you opened a new terminal, enter the password there again; environment variables do not automatically carry across terminals. Never commit a password, credential file, or full ODBC connection string.

The local connection uses ODBC Driver 18 with encryption and `TrustServerCertificate=yes`; the latter is **for local development**, not a recommended production certificate policy.

### 5. Deploy database objects

**Review the SQL scripts before running this step:** deployment creates or alters database objects. The current deployment script is explicitly targeted at `127.0.0.1,14334` and database `HybridRetrieval`.

```bash
python scripts/sqlserver/deploy_fts_database.py
```

Deployment order: `01_schema.sql` → `02_views.sql` → `03_triggers.sql` → `05_fulltext.sql`. `04_acceptance_test.sql` is not executed automatically. The script checks that a full-text index exists after deployment.

### 6. Import the sample corpus

The repository includes **30 sample documents** at `examples/sqlserver/demo_documents.json` with `title` and `content` fields. The importer creates MiniLM embeddings and uses source identifier `sqlserver_demo_v1`.

```bash
python scripts/sqlserver/import_demo_documents.py
```

**Warning:** This command **writes to the database**. Run it only against the intended demo database; review the importer's behavior before rerunning or using it on non-demo data. The importer is designed to avoid duplicate imports for its demo source/title records, but this is not a substitute for database backups.

### 7. Start the API

In a terminal with the virtual environment, password, and server variables configured:

```bash
MSSQL_SERVER='127.0.0.1,14334' \
python -m uvicorn backend.api.sqlserver_main:app \
  --host 127.0.0.1 --port 8001
```

API documentation is available at `http://127.0.0.1:8001/docs` when the server is running.

### 8. Start the frontend

In a **second terminal**, from the repository root:

```bash
cd frontend
printf 'VITE_BACKEND=sqlserver\nVITE_SQLSERVER_API_BASE=\n' > .env.sqlserver
npm install
npm run dev -- --mode sqlserver
```

Open `http://localhost:5173/`. The Vite proxy forwards `/search`, `/documents`, and `/statistics` to `http://127.0.0.1:8001`. Depending on local DNS/socket behavior, Vite may listen on IPv6 localhost (`::1`), so a failed request to `127.0.0.1:5173` alone does not prove the frontend is down.

## API overview

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/search/lexical` | SQL Server FTS |
| `POST` | `/search/vector` | MiniLM + exact cosine search |
| `POST` | `/search/hybrid` | FTS + vector + weighted RRF |
| `POST` | `/documents` | Create a document |
| `GET` | `/documents` | List documents |
| `GET` | `/documents/{id}` | Retrieve a document |
| `PUT` | `/documents/{id}` | Update a document |
| `DELETE` | `/documents/{id}` | Delete a document |
| `POST` | `/documents/{id}/tags` | Add a tag |
| `GET` | `/documents/{id}/tags` | List tags |
| `GET` | `/statistics/overview` | Database and search summary |
| `GET` | `/statistics/history` | Recent search history |
| `GET` | `/statistics/audit` | Recent document audit events |

The search router retains some **legacy API enum values** (for example `corpus="application"` and `lexical_backend="postgresql_fts"`) for compatibility. **Despite that name, the SQL Server branch uses SQL Server FTS, not PostgreSQL FTS.** Check the interactive OpenAPI docs for exact request schemas before integrating a client.

## Validation and tests

Previously exercised in the local development environment:

- SQL Server connectivity and FTS/vector/hybrid search.
- Hybrid RRF ranking checks and HTTP integration tests.
- Document create/read/update/delete, tag operations, and cascading deletes.
- FTS update visibility checks (eventual consistency).
- Search-history, audit-trigger, and statistics dashboard behavior.
- React production build.

Example checks (require a running backend and configured database):

```bash
python scripts/sqlserver/test_demo_search.py
python scripts/sqlserver/test_hybrid_retrieval.py
python scripts/sqlserver/test_document_crud.py
python scripts/sqlserver/test_fts_consistency.py

cd frontend
npm run build -- --mode sqlserver
```

**Some tests create, update, or delete records.** Review test code and use a disposable database where appropriate. A successful frontend build does not replace browser-based integration testing.

## Benchmark plan: SciFact

A **separate** SQL Server database (proposed name: `HybridRetrievalSciFact`) is planned to isolate evaluation data from the interactive demo.

| System | Candidate retrieval | Evaluation |
| --- | --- | --- |
| Lexical | SQL Server FTS | nDCG@10, Recall@10, MRR@10 |
| Dense | MiniLM exact cosine | nDCG@10, Recall@10, MRR@10 |
| Hybrid | Weighted RRF | nDCG@10, Recall@10, MRR@10 |

The planned latency analysis includes mean, median, and p95. Experiments should use consistent query sets, relevance judgments, warmup rules, and timing boundaries. **No SciFact benchmark numbers are claimed in this README.**

## Limitations and engineering notes

1. **FTS ≠ BM25.** SQL Server FTS ranking is not a BM25 implementation. Natural-language queries require an explicit, documented FTS query construction strategy.
2. **Exact vector search ≠ ANN.** Current SQL computes cosine distances directly; scalability at larger corpus sizes has not been demonstrated.
3. **FTS consistency is eventual.** Updates may take time to appear in the full-text index.
4. **Search history is not a benchmark.** The dashboard includes manual and test queries; observed average latencies are not controlled comparisons.
5. **Latency boundaries require normalization.** Logging and request-processing overhead may differ between endpoints; use consistent end-to-end measurements for formal comparisons.
6. **External FTS package.** The `.deb` is excluded from Git; rebuilding the image requires obtaining a compatible package separately.
7. **Local-development security.** SA login, trusted server certificates, and the sample Docker command are not production hardening guidance.
8. **No clean-room deployment certification yet.** The workflow has not been independently repeated on a fresh machine.

## Versioning and safety

The SQL Server implementation is maintained on `feature/sqlserver-migration`. Two local milestones established before this README were:

- `361031b` — SQL Server hybrid retrieval platform and dashboard.
- `cbdca98` — Version-controlled, 30-document demo corpus.

Do not commit `.env` files, database passwords, downloaded `.deb` packages, local virtual environments, or model artifacts. The repository's `.gitignore` excludes these classes of files.

## License and attribution

See the repository's existing license and attribution files, if present. This README does **not** introduce or change the project's license. SQL Server, FastAPI, React, and Sentence Transformers are third-party technologies governed by their respective licenses and terms.
