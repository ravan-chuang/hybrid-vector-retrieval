# Hybrid Vector Retrieval — SQL Server 2025

**A full-stack hybrid search system combining SQL Server 2025 Full-Text Search, native `VECTOR(384)`, BGE embeddings, and weighted Reciprocal Rank Fusion (RRF).**

[![SQL Server](https://img.shields.io/badge/SQL%20Server-2025-CC2927)](https://www.microsoft.com/sql-server)
[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/UI-React%20%2B%20Vite-61DAFB)](https://react.dev/)

> **Status — December 2026:** The SQL Server implementation, 30-document BGE demo, local deployment checks, and React build/tests have been validated on the development machine. Independent installation on another computer and production readiness have **not** been verified. This implementation is maintained on the [`feature/sqlserver-migration`](https://github.com/ravan-chuang/hybrid-vector-retrieval/tree/feature/sqlserver-migration) branch.

## Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Database design](#database-design)
- [Retrieval methods](#retrieval-methods)
- [FiQA benchmark](#fiqa-benchmark)
- [Quick start: SQL Server demo](#quick-start-sql-server-demo)
- [API reference](#api-reference)
- [Testing and verification](#testing-and-verification)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Future work](#future-work)
- [License and acknowledgments](#license-and-acknowledgments)

## Overview

Traditional keyword search can miss semantically related documents, while dense retrieval may underweight exact terminology. This project explores both approaches in a **single SQL Server 2025 application**:

1. Retrieve lexical candidates using SQL Server native Full-Text Search (FTS).
2. Encode the query with `BAAI/bge-small-en-v1.5` and retrieve dense candidates using native `VECTOR(384)` and exact cosine distance.
3. Merge both ranked candidate lists using **weighted RRF**.
4. Serve the results through FastAPI and an interactive React dashboard.

The system also demonstrates relational database features beyond retrieval: document/tag management, foreign keys, views, triggers, search history, and document audit records.

**Important distinctions:** SQL Server FTS is **not BM25**; the current dense retrieval uses an **exact vector scan**, not an ANN index; and the 30-document demo is separate from the larger FiQA evaluation.

## Features

| Area | Implementation |
| --- | --- |
| Lexical search | SQL Server FTS, including `CONTAINSTABLE` / `FREETEXTTABLE` in evaluation workflows |
| Semantic search | BGE-small-en-v1.5, normalized 384-dimensional embeddings, exact cosine distance |
| Hybrid search | Configurable weighted Reciprocal Rank Fusion |
| Document management | Create, read, update, delete, and list documents |
| Tag management | Add, list, and remove document tags |
| Database observability | Search history, aggregate statistics, and document audit trail |
| User interface | React Search, Documents, and Statistics pages |
| Deployment | Isolated Docker Compose SQL Server demo, initialization script, importer, and verification script |
| Evaluation | BEIR FiQA DEV/TEST, retrieval metrics and SQL-query latency measurements |

## Architecture

```text
                     Browser / React + Vite (:5174)
                                  |
                         /search /documents
                            /statistics
                                  |
                         FastAPI (:8002)
                                  |
                +-----------------+-----------------+
                |                                   |
       Lexical retrieval                    Dense retrieval
       SQL Server FTS                      BGE-small-en-v1.5
       chunk text search                   query embedding
                |                                   |
         Lexical candidates                  VECTOR(384)
                |                            exact cosine
                |                                   |
                +-----------------+-----------------+
                                  |
                             Weighted RRF
                                  |
                           Ranked results
                                  |
                    SQL Server 2025 (:14336)
             Documents / Chunks / Tags / Views
                Search History / Audit Triggers
```

The demo ports above are **local defaults for the isolated Compose deployment**, not public endpoints. The frontend uses Vite's development proxy; the SQL Server container binds to `127.0.0.1`.

## Database design

The main schema is defined in [`database/sqlserver/01_schema.sql`](database/sqlserver/01_schema.sql), with related views, triggers, and FTS setup in the same directory.

| Table | Purpose |
| --- | --- |
| `dbo.users` | Optional application user metadata |
| `dbo.documents` | Document title, source, author, publication year, timestamps |
| `dbo.document_chunks` | Chunk text and native `VECTOR(384)` embedding |
| `dbo.tags` | Unique tag names |
| `dbo.document_tags` | Many-to-many document/tag association |
| `dbo.search_history` | Query type, result count, recorded latency, timestamp |
| Document audit table | Tracks relevant document changes through database triggers |

`document_chunks.document_id` references `documents.document_id` with `ON DELETE CASCADE`. Document tags use a composite primary key. Search-history timestamps and chunk foreign keys have supporting indexes. The deployment applies:

```text
database/sqlserver/01_schema.sql
                 02_views.sql
                 03_triggers.sql
                 05_fulltext.sql
```

The `04_acceptance_test.sql` script is separate and is **not** run by the automated initializer.

## Retrieval methods

### 1. Lexical — SQL Server Full-Text Search

SQL Server's native FTS indexes document-chunk text. It provides keyword-oriented retrieval without deploying an external search service. **Its relevance score must not be described as BM25.** Full-text index updates may become visible asynchronously.

### 2. Dense — exact vector search

The demo uses [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), producing normalized 384-dimensional embeddings stored in SQL Server's native vector column. Candidate retrieval computes cosine distance using `VECTOR_DISTANCE` and ranks by ascending distance.

This is an **exact** method; no HNSW, IVF, or other approximate nearest-neighbor index is claimed.

### 3. Hybrid — weighted Reciprocal Rank Fusion

Given lexical and dense rankings, each candidate document receives:

```text
RRF(d) = w_lex / (k + rank_lex(d))
       + w_dense / (k + rank_dense(d))

w_lex + w_dense = 1
```

A missing candidate contributes zero for that retrieval branch. The demo exposes a lexical-weight control in the Search UI. The FiQA evaluation selected a separate weight on the DEV split; **demo slider defaults and benchmark tuning are not the same experiment**.

## FiQA benchmark

The completed benchmark uses **BEIR FiQA** in a separate SQL Server evaluation database. It is not required to run the 30-document demo.

| Setting | Value |
| --- | --- |
| Corpus | 57,638 documents/chunks |
| Model | `BAAI/bge-small-en-v1.5` |
| Vector representation | `VECTOR(384)` |
| Development queries | 500 |
| Test queries | 648 |
| Hybrid fusion | Weighted RRF, `k = 60` |
| Selected DEV weights | Lexical `0.1`, dense `0.9` |
| Candidate depth | Top 100 per retriever |

### Held-out TEST results

| Method | nDCG@10 ↑ | Recall@10 ↑ | MRR@10 ↑ | SQL p95 latency ↓ |
| --- | ---: | ---: | ---: | ---: |
| `CONTAINSTABLE` | 0.0357 | 0.0550 | 0.0398 | 47.0 ms |
| `FREETEXTTABLE` | 0.2002 | 0.2678 | 0.2399 | 85.2 ms |
| Dense (exact cosine) | 0.3848 | 0.4396 | 0.4650 | 72.1 ms |
| **Hybrid (FREETEXT + Dense)** | **0.3926** | **0.4529** | **0.4734** | 157.2 ms |

Relative to dense retrieval, hybrid improved nDCG@10 by approximately **2.03%**, Recall@10 by **3.03%**, and MRR@10 by **1.81%**. These are **small observed improvements**, not evidence of a statistically significant gain: a previously examined bootstrap confidence interval for the difference crossed zero.

**Latency scope:** these p95 values measure the retrieval-side SQL timings used in the experiment. They **exclude query embedding generation and other API/client overhead**; hybrid timing combines the component retrieval timings and is not a measured end-to-end HTTP p95. The experiment does not establish production-scale throughput or ANN performance.

Benchmark code is available under [`scripts/sqlserver/`](scripts/sqlserver/), including `benchmark_fiqa_full.py` and `benchmark_fiqa_pilot.py`. The local FiQA dataset and generated benchmark output are excluded from Git; reproducing the benchmark requires obtaining the dataset and provisioning the separate evaluation database.

## Quick start: SQL Server demo

### Prerequisites

- Docker Desktop / Docker Engine with `linux/amd64` support and sufficient RAM for SQL Server 2025.
- Python **3.12 or 3.13**, plus Microsoft **ODBC Driver 18 for SQL Server** installed on the host. Installing `pyodbc` alone is not sufficient.
- Node.js and npm (use a version supported by the repository's Vite installation).
- A compatible SQL Server 2025 FTS package named `mssql-server-fts.deb`, obtained separately through an authorized source. **This file is not distributed in the repository.**
- Internet access on the first run to download Python packages and the embedding model.

> **Apple Silicon:** the SQL Server container is configured as `linux/amd64` and runs under emulation. Performance may differ from a native x86-64 machine.
>
> **Safety:** use the dedicated demo container on **port 14336**. Do **not** reset or delete other SQL Server containers or volumes, especially any separate FiQA benchmark database.

### 1. Clone the SQL Server branch

```bash
git clone https://github.com/ravan-chuang/hybrid-vector-retrieval.git
cd hybrid-vector-retrieval
git switch feature/sqlserver-migration
```

If you already have the repository, use its existing directory instead.

### 2. Obtain the FTS package and build the image

Place the compatible FTS installation package at:

```text
deployment/sqlserver-fts/mssql-server-fts.deb
```

Build the local image:

```bash
docker build --platform linux/amd64 \
  -t hybrid-sqlserver2025-fts:test \
  deployment/sqlserver-fts
```

The Dockerfile depends on the externally supplied package and its compatibility with the SQL Server base image. This is **not** a fully self-contained public installer.

### 3. Set the SQL Server password

In **zsh**, enter the password without echoing it:

```bash
read -s 'MSSQL_PASSWORD?SQL Server SA password: '
echo
export MSSQL_PASSWORD
```

Use the password for the dedicated demo instance. Environment variables are scoped to the current terminal session; repeat this step in new shells that connect to the database. Do not commit passwords or a populated `.env` file.

### 4. Start the isolated SQL Server container

From the repository root:

```bash
docker compose -f deployment/sqlserver-demo/compose.yaml up -d --no-build

docker ps --filter 'name=hybrid-sqlserver2025-demo-compose'
```

The Compose service maps `127.0.0.1:14336` to SQL Server port `1433` and uses a dedicated persistent volume. Allow time for SQL Server to finish starting before initialization.

### 5. Install Python dependencies

```bash
python3 -m venv .venv-sqlserver
source .venv-sqlserver/bin/activate
python -m pip install -r requirements-sqlserver.txt
```

Make sure **ODBC Driver 18** is available to `pyodbc` on the host.

### 6. Initialize the database (fresh instance only)

First inspect the target and SQL scripts without writing anything:

```bash
python deployment/sqlserver-demo/setup.py
```

On a **new** demo instance, apply the schema:

```bash
python deployment/sqlserver-demo/setup.py --apply
```

This script is explicitly targeted at `127.0.0.1,14336` and database `HybridRetrieval`. It **refuses to modify an existing target database**. Do not use it as an upgrade or migration script.

### 7. Import the 30-document BGE corpus

```bash
MSSQL_SERVER='127.0.0.1,14336' \
EMBEDDING_MODEL='BAAI/bge-small-en-v1.5' \
python scripts/sqlserver/import_demo_documents.py
```

For an empty demo database, the expected output includes:

```text
Inserted: 30
Skipped: 0
DEMO IMPORT: PASS
```

The importer writes to the database and skips existing demo records based on source/title. Use it only with the intended demo database. The model used for **query embeddings must match** the model used for document embeddings.

### 8. Start FastAPI

Keep this terminal running, with the virtual environment active and `MSSQL_PASSWORD` exported:

```bash
MSSQL_SERVER='127.0.0.1,14336' \
MSSQL_DATABASE='HybridRetrieval' \
EMBEDDING_MODEL='BAAI/bge-small-en-v1.5' \
python -m uvicorn backend.api.sqlserver_main:app \
  --host 127.0.0.1 --port 8002
```

API documentation: `http://127.0.0.1:8002/docs`.

### 9. Start React in a second terminal

```bash
cd frontend
cp .env.sqlserver.example .env.sqlserver
npm install

VITE_SQLSERVER_PROXY_TARGET='http://127.0.0.1:8002' \
npm run dev -- \
  --mode sqlserver \
  --host 127.0.0.1 \
  --port 5174 \
  --strictPort
```

Open **`http://127.0.0.1:5174`**. The dashboard provides **Search**, **Documents**, and **Statistics** tabs. The proxy forwards `/search`, `/documents`, and `/statistics` to FastAPI at port 8002.

> If you already have a working `frontend/.env.sqlserver`, do not overwrite it unnecessarily. The example file contains only non-secret configuration.

### 10. Verify the demo

In a terminal with the Python environment and `MSSQL_PASSWORD` configured, from the repository root:

```bash
python deployment/sqlserver-demo/verify.py
```

The verification script checks SQL Server 2025 + FTS, 30 documents, 30 chunks, 30 embeddings, the full-text index, all three search endpoints, and all three statistics endpoints.

Previously observed on the developer's clean local demo:

```text
RESULT: 11 PASS / 0 FAIL
SQL SERVER DEMO: PASS
```

**Important:** the verifier expects **exactly 30** documents/chunks/embeddings. If you add documents in the UI, those count checks may fail even if the application is functioning correctly. Run it against the original clean demo dataset or adjust the verification approach for a modified database. Search tests can create search-history entries.

### Stop services safely

Stop FastAPI and Vite with `Ctrl+C`. Stop the SQL Server container with:

```bash
docker compose -f deployment/sqlserver-demo/compose.yaml down
```

This preserves the named database volume. **Do not use `down -v` unless you intentionally want to delete the demo data.**

## API reference

FastAPI's OpenAPI documentation at `/docs` is the source of truth for request/response schemas.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/search/lexical` | Full-text search |
| `POST` | `/search/vector` | Exact dense retrieval |
| `POST` | `/search/hybrid` | Weighted RRF hybrid search |
| `GET` / `POST` | `/documents` | List / create documents |
| `GET` / `PUT` / `DELETE` | `/documents/{document_id}` | Read / update / delete document |
| `GET` / `POST` | `/documents/{document_id}/tags` | List / add tags |
| `DELETE` | `/documents/{document_id}/tags/{tag_id}` | Remove a tag |
| `GET` | `/statistics/overview` | Overview statistics |
| `GET` | `/statistics/history` | Search history |
| `GET` | `/statistics/audit` | Audit events |

Example hybrid request (with the API running):

```bash
curl -sS -X POST 'http://127.0.0.1:8002/search/hybrid' \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "machine learning",
    "corpus": "application",
    "lexical_backend": "postgresql_fts",
    "top_k": 5,
    "candidate_k": 20,
    "rrf_k": 60,
    "lexical_weight": 0.5,
    "dense_weight": 0.5
  }'
```

**Legacy naming:** the SQL Server API still accepts `lexical_backend="postgresql_fts"` for compatibility. In this branch, it routes to **SQL Server FTS**, not PostgreSQL. The field name is a compatibility detail, not a statement about the underlying database.

## Testing and verification

### Frontend checks

```bash
cd frontend
npm test
npm run lint
npm run build -- --mode sqlserver
```

Most recently observed locally (December 2026): **3/3 tests passed**, **0 lint warnings/errors**, and a successful production build. These checks do not replace browser-level end-to-end testing.

### Backend and database checks

The dedicated verifier is:

```bash
python deployment/sqlserver-demo/verify.py
```

Additional test scripts under `scripts/sqlserver/` cover retrieval and document behavior. **Review them before running:** some create, modify, or delete records. Use a disposable database for destructive tests.

Recommended manual acceptance flow: create a document, check lexical/vector/hybrid retrieval, update its content, verify FTS visibility after indexing, inspect search history and audit events, then delete it and confirm it no longer appears. This broader flow should not be marked complete solely because the 11-check smoke test passed.

## Repository layout

```text
backend/api/                      FastAPI application, routers, services
database/sqlserver/              Schema, views, triggers, FTS, acceptance SQL
database/sqlserver/fiqa/         FiQA-specific SQL definitions
deployment/sqlserver-demo/       Isolated Compose demo, setup, verifier, guide
deployment/sqlserver-fts/        Custom FTS-enabled SQL Server image definition
examples/sqlserver/             Version-controlled 30-document demo corpus
frontend/                       React/Vite UI and tests
scripts/sqlserver/              Import, deployment, testing, FiQA evaluation
docs/                           Additional setup documentation
requirements-sqlserver.txt      Python dependencies for SQL Server integration
```

For a more detailed operational walkthrough, see [`deployment/sqlserver-demo/README.md`](deployment/sqlserver-demo/README.md).

## Limitations

1. **No claim of statistical significance.** FiQA hybrid gains over dense are modest, and the inspected confidence interval crossed zero.
2. **FTS is not BM25.** SQL Server's native FTS ranking should not be equated with BM25.
3. **Exact vector search, not ANN.** Large-scale indexing, throughput, and ANN comparisons remain future work.
4. **SQL-only latency scope.** Benchmark p95 values do not represent full request latency or embedding inference time.
5. **FTS update lag.** Full-text index updates may not be immediately searchable.
6. **External FTS binary dependency.** The custom Docker image requires a compatible `.deb` that is not checked into Git.
7. **Limited portability evidence.** A fresh local Docker volume was validated, but installation on an independent machine has not been demonstrated.
8. **Development-only security configuration.** Local SA access, trusted server certificates, and development ports are not a production security model.
9. **Small interactive corpus.** The live demo has 30 sample documents; FiQA evaluation uses a separate database and workflow.
10. **Incomplete end-to-end acceptance coverage.** Unit tests and smoke checks do not prove every browser-to-database lifecycle scenario.

## Future work

- Add reproducible cross-machine deployment with a documented FTS package acquisition/build process.
- Automate full document lifecycle and FTS consistency acceptance tests.
- Benchmark true end-to-end latency, concurrency, and throughput under controlled conditions.
- Explore approximate nearest-neighbor indexing and compare recall/latency trade-offs.
- Improve application security (least-privilege accounts, credential management, TLS validation).
- Study query-dependent fusion and stronger lexical baselines with statistically supported comparisons.

## License and acknowledgments

See the repository's existing license and attribution files, where present. This README does not grant a new license. SQL Server, BGE, FastAPI, React, Vite, and BEIR/FiQA are third-party projects or technologies subject to their respective terms.

**Repository:** [ravan-chuang/hybrid-vector-retrieval](https://github.com/ravan-chuang/hybrid-vector-retrieval)  
**SQL Server branch:** [`feature/sqlserver-migration`](https://github.com/ravan-chuang/hybrid-vector-retrieval/tree/feature/sqlserver-migration)
