# Hybrid Vector Retrieval — SQL Server 2025

A full-stack hybrid search system combining SQL Server 2025 Full-Text Search, native `VECTOR(384)`, BGE embeddings, and weighted Reciprocal Rank Fusion (RRF).

[![SQL Server](https://img.shields.io/badge/SQL%20Server-2025-CC2927)](https://www.microsoft.com/sql-server) [![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB)](https://www.python.org/) [![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/) [![React](https://img.shields.io/badge/UI-React%20%2B%20Vite-61DAFB)](https://react.dev/)

> **Status — December 6, 2026:** Academic release candidate. The local demo, document lifecycle, embedding consistency, frontend checks and isolated SQL Server image startup have been validated. Independent cross-machine deployment and production readiness have not been established.

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Database design](#database-design)
- [Retrieval methods](#retrieval-methods)
- [FiQA benchmark](#fiqa-benchmark)
- [Quick start](#quick-start)
- [API reference](#api-reference)
- [Testing and verification](#testing-and-verification)
- [Deployment reproducibility](#deployment-reproducibility)
- [Repository layout](#repository-layout)
- [Limitations and future work](#limitations-and-future-work)
- [License and acknowledgments](#license-and-acknowledgments)

## Overview

Keyword retrieval captures exact terminology, while dense retrieval captures semantic relationships. This project combines both approaches in a single SQL Server 2025 application. It also demonstrates relational database design through document and tag management, foreign keys, views, triggers, search history and audit records.

| Feature | Implementation |
| --- | --- |
| Lexical retrieval | Native SQL Server Full-Text Search (FTS) |
| Dense retrieval | BGE-small-en-v1.5, normalized 384-dimensional vectors, exact cosine distance |
| Hybrid retrieval | Configurable weighted RRF |
| Document management | Create, read, update, delete, list and tag management |
| Observability | Search history, statistics and document audit trail |
| Interface | React Search, Documents and Statistics pages |
| Deployment | Docker Compose, pinned SQL Server image, FTS package checksum, initialization and import scripts |
| Evaluation | Separate BEIR FiQA DEV/TEST benchmark |

## Architecture

```text
Browser / React + Vite (:5174)
              |
        Vite proxy
              |
       FastAPI (:8002)
              |
       +------+------+
       |             |
 SQL Server FTS   BGE query embedding
       |             |
 Lexical ranks    VECTOR(384)
                  Exact cosine ranks
       |             |
       +------+------+
              |
         Weighted RRF
              |
         Ranked results

 SQL Server 2025 (:14336)
 Documents / Chunks / Tags / Users
 Views / Audit Trigger / Search History
```

All demo endpoints bind to loopback. The frontend development proxy forwards search, document and statistics requests to FastAPI. The interactive demo and FiQA evaluation use separate databases.

## Database design

| Table | Purpose |
| --- | --- |
| `dbo.users` | Optional user metadata |
| `dbo.documents` | Document metadata |
| `dbo.document_chunks` | Chunk content and native `VECTOR(384)` embeddings |
| `dbo.tags` | Unique tag names |
| `dbo.document_tags` | Many-to-many document/tag association |
| `dbo.search_history` | Query type, result count, latency and timestamp |
| `dbo.document_audit` | Document change audit trail |

Four foreign keys were observed: chunk-to-document, document-tag-to-document and document-tag-to-tag use `ON DELETE CASCADE`; search-history-to-user uses `ON DELETE SET NULL`. The document/tag association has a composite primary key. Chunk foreign keys and history timestamps have supporting indexes.

Views: `v_document_summary`, `v_search_statistics`. Trigger: `trg_documents_audit` on `documents`. Full-text index: `document_chunks`, enabled with automatic change tracking.

The initializer applies `database/sqlserver/01_schema.sql`, `02_views.sql`, `03_triggers.sql` and `05_fulltext.sql`. The separate `04_acceptance_test.sql` is not executed by the initializer.

## Retrieval methods

### Lexical search

Native SQL Server FTS indexes chunk text. Evaluation includes `CONTAINSTABLE` and `FREETEXTTABLE`. SQL Server FTS relevance scores are **not BM25**. Index changes may become visible asynchronously.

### Dense search

[`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) produces normalized 384-dimensional embeddings. SQL Server `VECTOR_DISTANCE` computes cosine distance; smaller distances rank higher. This is exact retrieval, not HNSW, IVF or another ANN method.

### Hybrid search

```text
RRF(d) = w_lex / (k + rank_lex(d))
       + w_dense / (k + rank_dense(d))
```

A missing candidate contributes zero for that branch. The UI exposes a lexical-weight control; the complementary dense weight is used in the demo. Benchmark weights were selected separately on DEV.

## FiQA benchmark

| Setting | Value |
| --- | --- |
| Corpus | 57,638 documents/chunks |
| Model | BAAI/bge-small-en-v1.5 |
| Representation | VECTOR(384) |
| DEV queries | 500 |
| TEST queries | 648 |
| RRF k | 60 |
| DEV-selected weights | Lexical 0.1, dense 0.9 |
| Candidate depth | 100 per retriever |

### Held-out TEST results

| Method | nDCG@10 ↑ | Recall@10 ↑ | MRR@10 ↑ | SQL p95 ↓ |
| --- | ---: | ---: | ---: | ---: |
| CONTAINSTABLE | 0.0357 | 0.0550 | 0.0398 | 47.0 ms |
| FREETEXTTABLE | 0.2002 | 0.2678 | 0.2399 | 85.2 ms |
| Dense | 0.3848 | 0.4396 | 0.4650 | 72.1 ms |
| Hybrid (FREETEXT + Dense) | **0.3926** | **0.4529** | **0.4734** | 157.2 ms |

Hybrid shows observed relative gains of approximately 2.03% nDCG@10, 3.03% Recall@10 and 1.81% MRR@10 over dense retrieval, at higher SQL latency. These modest gains do not establish statistical significance. SQL timings exclude embedding inference and API/client overhead; hybrid timing combines component SQL retrieval timings, not end-to-end HTTP latency.

Benchmark scripts include `scripts/sqlserver/benchmark_fiqa_full.py` and `benchmark_fiqa_pilot.py`. The dataset and generated outputs are excluded from Git. Reproduction requires the separate FiQA database and dataset; the benchmark is not required for the live demo.

## Quick start

### Prerequisites

- Docker with linux/amd64 support and sufficient memory; Apple Silicon uses emulation.
- Python 3.12 or 3.13 and host Microsoft ODBC Driver 18 for SQL Server.
- Node.js/npm compatible with the repository's Vite version.
- Internet access for dependencies, the FTS package and embedding model.
- A strong SQL Server SA password for the isolated demo.

Use only the dedicated demo on port 14336. Never reset the separate FiQA database or unrelated Docker volumes.

### 1. Clone

```bash
git clone --branch feature/sqlserver-migration https://github.com/ravan-chuang/hybrid-vector-retrieval.git
cd hybrid-vector-retrieval
```

### 2. Download and build FTS image

```bash
bash deployment/sqlserver-fts/download_fts.sh
docker build --platform linux/amd64 \
  -t hybrid-sqlserver2025-fts:test deployment/sqlserver-fts
```

The downloader validates the pinned package SHA-256 and skips a valid existing package. The Dockerfile independently checks the checksum before extraction. The binary is excluded from Git.

### 3. Configure credentials

In zsh:

```bash
read -s 'MSSQL_PASSWORD?SQL Server SA password: '
echo
export MSSQL_PASSWORD
```

In Bash, use `read -rs -p 'SQL Server SA password: ' MSSQL_PASSWORD; echo; export MSSQL_PASSWORD`. Repeat in each terminal requiring database access. Do not commit credentials.

### 4. Start SQL Server

```bash
docker compose -f deployment/sqlserver-demo/compose.yaml up -d --no-build
docker ps --filter name=hybrid-sqlserver2025-demo-compose
```

The named volume preserves demo data. Wait until SQL Server accepts connections.

### 5. Install Python dependencies

```bash
python3 -m venv .venv-sqlserver
source .venv-sqlserver/bin/activate
python -m pip install -r requirements-sqlserver.txt
```

### 6. Initialize a fresh database only

```bash
python deployment/sqlserver-demo/setup.py
python deployment/sqlserver-demo/setup.py --apply
```

The first command is a dry run. The initializer targets `127.0.0.1,14336`, database `HybridRetrieval`, and refuses an existing target database. It is not an upgrade script.

### 7. Import the demo corpus

```bash
MSSQL_SERVER='127.0.0.1,14336' \
EMBEDDING_MODEL='BAAI/bge-small-en-v1.5' \
python scripts/sqlserver/import_demo_documents.py
```

Expected on a fresh database: 30 inserted, 0 skipped. The importer skips existing source/title pairs. Query and document embedding models must match.

### 8. Start FastAPI

Keep the virtual environment active and password exported:

```bash
MSSQL_SERVER='127.0.0.1,14336' \
MSSQL_DATABASE='HybridRetrieval' \
EMBEDDING_MODEL='BAAI/bge-small-en-v1.5' \
python -m uvicorn backend.api.sqlserver_main:app --host 127.0.0.1 --port 8002
```

OpenAPI: `http://127.0.0.1:8002/docs`.

### 9. Start React in a second terminal

```bash
cd frontend
[ -f .env.sqlserver ] || cp .env.sqlserver.example .env.sqlserver
npm ci
VITE_SQLSERVER_PROXY_TARGET='http://127.0.0.1:8002' \
npm run dev -- --mode sqlserver --host 127.0.0.1 --port 5174 --strictPort
```

If a lockfile is unavailable, use `npm install` instead. Open `http://127.0.0.1:5174`. Keep the backend and frontend running.

### 10. Verify

In a third terminal, return to the repository root, activate the virtual environment and export `MSSQL_PASSWORD` as above.

```bash
python deployment/sqlserver-demo/verify.py
```

Expected: `11 PASS / 0 FAIL`. This verifier expects exactly 30 documents, chunks and embeddings. Additional documents may cause count checks to fail even when the system works.

### Stop safely

Stop Vite and FastAPI with Ctrl+C. To stop SQL Server while preserving its named volume:

```bash
docker compose -f deployment/sqlserver-demo/compose.yaml down
```

Do not use `down -v` unless intentionally deleting demo data.

## API reference

The running OpenAPI documentation is authoritative for request and response schemas.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | `/search/lexical` | FTS |
| POST | `/search/vector` | Exact dense retrieval |
| POST | `/search/hybrid` | Weighted RRF |
| GET / POST | `/documents` | List/create documents |
| GET / PUT / DELETE | `/documents/{document_id}` | Read/update/delete |
| GET / POST | `/documents/{document_id}/tags` | List/add tags |
| DELETE | `/documents/{document_id}/tags/{tag_id}` | Remove tag |
| GET | `/statistics/overview` | Overview |
| GET | `/statistics/history` | Search history |
| GET | `/statistics/audit` | Audit events |

```bash
curl -sS -X POST 'http://127.0.0.1:8002/search/hybrid' \
  -H 'Content-Type: application/json' \
  -d '{"query":"machine learning","corpus":"application","lexical_backend":"postgresql_fts","top_k":5,"candidate_k":20,"rrf_k":60,"lexical_weight":0.5,"dense_weight":0.5}'
```

The legacy `postgresql_fts` enum routes to SQL Server FTS in this branch. It does not indicate PostgreSQL is running.

## Testing and verification

### Recorded local results — December 6, 2026

| Suite | Passed | Failed |
| --- | ---: | ---: |
| Deployment verification | 11 | 0 |
| CRUD E2E | 22 | 0 |
| SQL data integrity | 6 | 0 |
| Audit and search history | 9 | 0 |
| Embedding consistency | 11 | 0 |
| Frontend tests | 3 | 0 |
| Release candidate smoke test | 3 | 0 |
| **Total** | **65** | **0** |

Repeated regression runs are not counted again. These are executed checks, not independent test cases or source-code coverage. SQL integrity, audit/history and RC smoke checks were performed with ad hoc scripts. The RC smoke test verified connectivity, engine version and FTS installation, not the full application on the new image.

### Repeatable scripts

With the original 30-document demo, backend, frontend proxy and credentials configured:

```bash
python deployment/sqlserver-demo/verify.py
python deployment/sqlserver-demo/verify_crud.py
python deployment/sqlserver-demo/verify_embedding.py
python deployment/sqlserver-demo/verify.py
```

CRUD and embedding tests create, update and delete temporary documents. They retain audit/history entries. Run only on the dedicated demo with no concurrent edits. Inspect failures before retrying; interrupted requests may leave temporary records.

### Database observations

- Original document IDs preserved; 30 documents and 30 chunks remained.
- Zero orphan chunks and missing embeddings.
- Audit events recorded INSERT, UPDATE and DELETE in order.
- 14 token-matched search-history entries: 8 keyword, 3 vector and 3 hybrid.
- FTS polling observed new content after approximately four seconds in the tested insert/update cases; this is not a general indexing SLA.

### Embedding update observation

| Metric | Value |
| --- | ---: |
| Dimensions before/after | 384 / 384 |
| Original L2 norm | 1.00000005 |
| Updated L2 norm | 0.99999999 |
| Cosine similarity | 0.45728484 |
| L2 difference | 1.04183990 |

Stored vectors changed after the tested content update, remained finite and normalized, and the temporary chunks were removed. This does not establish model accuracy for every input.

### Frontend

```bash
cd frontend
npm test
npm run lint
npm run build -- --mode sqlserver
```

Observed: 3/3 tests, zero lint warnings/errors, successful build. API-proxy E2E checks are not automated browser interaction tests.

## Deployment reproducibility

| Component | Validated value |
| --- | --- |
| SQL Server engine | 17.0.5065.9 (RTM-CU11), Developer |
| FTS package | 17.0.5065.9-3, amd64 |
| Platform | linux/amd64 |
| SQL Server base digest | `sha256:05644dad1266ca3d445d1e8f6d2ebb9a6a03df9a39376e0f7b48917356dca9d9` |
| FTS SHA-256 | `ae31f20bb1f868f3096b2b60d60f8562b5e31b208815d65e27829cf9282b7360` |

The [Microsoft package directory](https://packages.microsoft.com/ubuntu/24.04/mssql-server-2025/pool/main/m/mssql-server-fts/) listed the exact package version. The download script verified the existing local binary; the remote download path has not yet been exercised from an empty directory. The multi-stage Dockerfile extracts FTS files and copies them into the digest-pinned SQL Server image. This is a custom academic demo image, not a claim of vendor-supported production packaging.

The release candidate built successfully with partial cache reuse and started in a separate container on port 14337. SQL Server reported the expected version and `IsFullTextInstalled = 1`. The temporary container was removed; the original demo on 14336 remained operational. The Ubuntu extractor tag is mutable. Independent installation on another computer remains unverified.

## Repository layout

```text
backend/api/                      FastAPI application
database/sqlserver/              Schema, views, triggers, FTS, acceptance SQL
database/sqlserver/fiqa/         FiQA-specific SQL
deployment/sqlserver-demo/       Compose, setup, verification scripts, guide
deployment/sqlserver-fts/        Dockerfile, download_fts.sh, SHA256SUMS
examples/sqlserver/              Demo corpus
frontend/                       React/Vite UI and tests
scripts/sqlserver/              Import, testing and benchmark scripts
docs/                           Additional documentation
requirements-sqlserver.txt      Python dependencies
```

See [the deployment guide](deployment/sqlserver-demo/README.md) for additional operational details. This root README documents the updated FTS acquisition procedure.

## Limitations and future work

- FiQA improvements are descriptive; statistical significance is not established.
- Native FTS is not BM25; dense retrieval is exact rather than ANN.
- Benchmark latency is SQL-side, not end-to-end HTTP latency.
- FTS updates are asynchronous; polling is required for consistency checks.
- The live demo is small and separate from the FiQA evaluation.
- The FTS binary is an external dependency. Full cross-machine deployment, uncached rebuild and fresh remote package download remain unverified.
- Local SA access and trusted certificates are development settings, not production security controls.
- Comprehensive concurrency, throughput, failure recovery, browser automation and security tests remain future work.

Future directions include ANN recall/latency comparisons, stronger lexical baselines, query-dependent fusion, end-to-end latency measurements, least-privilege access and automated clean-machine deployment.

## License and acknowledgments

See existing repository license and attribution files, where present. This README grants no new license. SQL Server, BGE, FastAPI, React, Vite and BEIR/FiQA are third-party technologies subject to their respective terms.

**Repository:** [ravan-chuang/hybrid-vector-retrieval](https://github.com/ravan-chuang/hybrid-vector-retrieval)

**SQL Server branch:** [`feature/sqlserver-migration`](https://github.com/ravan-chuang/hybrid-vector-retrieval/tree/feature/sqlserver-migration)
