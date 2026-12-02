# SQL Server 2025 Hybrid Retrieval — Setup Guide

## 1. Overview

This project implements a hybrid document retrieval system using:

- Microsoft SQL Server 2025
- SQL Server Full-Text Search (FTS)
- Native VECTOR(384) data type
- Exact cosine vector search
- Weighted Reciprocal Rank Fusion (RRF)
- Sentence Transformers: all-MiniLM-L6-v2
- FastAPI backend
- React and Vite frontend

The system supports document CRUD, tags, lexical search,
vector search, hybrid search, search history, audit logging,
and a statistics dashboard.

### Retrieval terminology

- Lexical retrieval: SQL Server native Full-Text Search.
- Dense retrieval: exact cosine distance using VECTOR_DISTANCE.
- Hybrid retrieval: weighted RRF of lexical and dense results.

SQL Server FTS is not described as BM25.
The implemented vector retrieval is exact search, not ANN.

## 2. Tested Development Environment

The current development environment is:

- macOS on Apple Silicon
- Docker Desktop
- SQL Server 2025 Linux container
- Python virtual environment
- Microsoft ODBC Driver 18 for SQL Server
- Node.js and npm

The SQL Server container runs with an FTS-enabled image.

Current local development endpoints:

| Component | Address |
|---|---|
| SQL Server | 127.0.0.1:14334 |
| FastAPI | http://127.0.0.1:8001 |
| React/Vite | http://localhost:5173 |

These values describe the tested local configuration,
not a production deployment.

## 3. SQL Server Docker Image

The project includes:

deployment/sqlserver-fts/Dockerfile

This Dockerfile uses:

mcr.microsoft.com/mssql/server:2025-latest

It extracts the FTS components from:

deployment/sqlserver-fts/mssql-server-fts.deb

The .deb file is intentionally excluded from Git because
it is a large installation package.

Before building the image, obtain the compatible SQL Server
2025 FTS package from an authorized Microsoft distribution
source and place it at the expected path.

The Dockerfile has been used in the local development setup.
A fresh-machine build has not yet been independently verified.

Do not commit the .deb file to Git.

### Existing local Docker configuration

The working development container uses:

| Setting | Value |
|---|---|
| Container name | hybrid-sqlserver2025-fts |
| Image | hybrid-sqlserver2025-fts:test |
| Host binding | 127.0.0.1:14334 |
| Container port | 1433 |
| Docker volume | hybrid_sqlserver2025_fts_data |
| Data directory | /var/opt/mssql |

The Docker volume persists database files independently
of the container lifecycle.

The container was confirmed running on December 2, 2026.

### Inspect the existing container

    docker ps --filter name=hybrid-sqlserver2025-fts

    docker port hybrid-sqlserver2025-fts

    docker volume inspect hybrid_sqlserver2025_fts_data

### Important safety note

Do not delete or recreate the existing container as part
of routine verification.

In particular, avoid:

    docker rm -f hybrid-sqlserver2025-fts

    docker volume rm hybrid_sqlserver2025_fts_data

Removing the database volume can permanently destroy
locally stored SQL Server data.

The complete clean-install Docker command has not yet
been independently verified.

## 4. SQL Server Connection Settings

The backend reads these environment variables:

| Variable | Description |
|---|---|
| MSSQL_PASSWORD | SQL Server password; required |
| MSSQL_SERVER | Server address; use 127.0.0.1,14334 |
| MSSQL_DATABASE | Database name; default HybridRetrieval |
| MSSQL_USER | SQL Server username; default sa |

The backend uses Microsoft ODBC Driver 18.

For local development, the connection enables encryption
and trusts the server certificate.

TrustServerCertificate=yes is a local development setting
and should not be treated as a production security default.

### Set the password

In zsh:

    read -s "MSSQL_PASSWORD?SQL Server SA Password: "
    echo
    export MSSQL_PASSWORD

Enter the password interactively.

Do not place passwords in source code or commit them to Git.

### Set the server

    export MSSQL_SERVER=127.0.0.1,14334

## 5. Python Environment

From the repository root:

    python3 -m venv .venv-sqlserver

Activate:

    source .venv-sqlserver/bin/activate

Install dependencies:

    python -m pip install -r requirements-sqlserver.txt

The requirements-sqlserver.txt file extends requirements.txt
and adds pyodbc.

Microsoft ODBC Driver 18 must also be installed at the
operating-system level.

Python package installation does not install the ODBC driver.

## 6. Database Schema

SQL scripts are located in:

database/sqlserver/

The deployment sequence is:

1. 01_schema.sql
2. 02_views.sql
3. 03_triggers.sql
4. 05_fulltext.sql

The repository also contains:

04_acceptance_test.sql

This acceptance-test script is not part of the automatic
deployment sequence.

### Deploy database objects

The current deployment script is:

    python scripts/sqlserver/deploy_fts_database.py

Important limitations:

- The script targets 127.0.0.1,14334.
- The target database is HybridRetrieval.
- The SQL Server container must already be running.
- The required SQL Server credentials must be configured.
- Deployment changes database objects and should not be
  executed against an unrelated database.

The script checks that the document_chunks full-text
index exists after deployment.

## 7. Demo Corpus

The version-controlled demo corpus is:

examples/sqlserver/demo_documents.json

It contains 30 documents.

Each document includes:

- title
- content

The importer is:

    python scripts/sqlserver/import_demo_documents.py

The importer generates 384-dimensional embeddings using:

sentence-transformers/all-MiniLM-L6-v2

The imported documents use the source identifier:

sqlserver_demo_v1

The current importer targets the HybridRetrieval database.

Do not run the importer against a database containing
important unrelated data without reviewing its behavior.

## 8. Start the FastAPI Backend

From the repository root:

    source .venv-sqlserver/bin/activate

    MSSQL_SERVER=127.0.0.1,14334 \
    python -m uvicorn backend.api.sqlserver_main:app \
      --host 127.0.0.1 \
      --port 8001

The MSSQL_PASSWORD environment variable must already
be available in the same terminal session.

The API exposes SQL Server search endpoints:

- POST /search/lexical
- POST /search/vector
- POST /search/hybrid

It also includes document, tag, and statistics endpoints.

## 9. Start the React Frontend

Open a second terminal.

From the repository root:

    cd frontend

Create the SQL Server frontend environment file:

    printf 'VITE_BACKEND=sqlserver\nVITE_SQLSERVER_API_BASE=\n' \
      > .env.sqlserver

Install dependencies:

    npm install

Start Vite:

    npm run dev -- --mode sqlserver

Open:

http://localhost:5173/

The Vite development proxy forwards:

- /search
- /documents
- /statistics

to:

http://127.0.0.1:8001

The frontend and backend must both be running.

## 10. Verification

The repository includes SQL Server verification scripts
under scripts/sqlserver/.

Previously exercised tests include:

- Database connection
- Hybrid retrieval
- Search HTTP endpoints
- Document CRUD
- Tags
- Full-text search consistency
- Demo search

Example:

    python scripts/sqlserver/test_demo_search.py

Some integration tests create and delete temporary
documents. Review each script before running it
against a database containing important data.

### Frontend build

From frontend/:

    npm run build -- --mode sqlserver

A successful build verifies frontend compilation.
It does not independently prove end-to-end correctness.

## 11. Known Limitations

### Full-Text Search

SQL Server native FTS is not BM25.

FTS uses asynchronous change tracking, so updates may not
be immediately visible in lexical search results.

### Vector Retrieval

The current SQL query computes exact cosine distance.

It does not use HNSW or another approximate nearest
neighbor index.

### Search Statistics

Search-history statistics contain development and test
requests.

They are not controlled benchmark measurements.

Search latency measurements should use a consistent
measurement boundary for formal experiments.

### Docker Reproducibility

The FTS-enabled Docker image requires an external
installation package excluded from Git.

A clean-machine setup remains to be validated.

### Database Isolation

The existing HybridRetrieval database is used for the
interactive demo.

Benchmark datasets should use a separate database,
such as HybridRetrievalSciFact.

## 12. Reproducibility Status

Verified in the existing local development environment:

- SQL Server FTS and VECTOR retrieval
- Hybrid RRF search
- Document CRUD and tags
- Search history and audit logging
- Statistics API and React dashboard
- Frontend production build
- Version-controlled 30-document demo corpus

Not yet independently verified:

- Installation from a fresh clone on another machine
- Rebuilding the FTS image without the original local files
- Complete fresh-database deployment
- Standard SciFact retrieval benchmark

These limitations should be disclosed in project reports.
