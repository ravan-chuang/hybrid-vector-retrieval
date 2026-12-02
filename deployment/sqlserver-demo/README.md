# SQL Server 2025 Hybrid Vector Retrieval Demo

## 1. Overview

This demo implements hybrid document retrieval using:

- Microsoft SQL Server 2025
- SQL Server Full-Text Search
- SQL Server VECTOR(384)
- BAAI/bge-small-en-v1.5
- Weighted Reciprocal Rank Fusion (RRF)
- FastAPI
- React + Vite

The demo uses 30 sample documents.

FiQA benchmark experiments are separate from this demo.

## 2. Requirements

- Docker Desktop
- Python 3.12 or 3.13
- Node.js and npm
- Microsoft ODBC Driver 18 for SQL Server
- Python dependencies from requirements-sqlserver.txt
- SQL Server 2025 Full-Text Search package

The Docker image is built using:

deployment/sqlserver-fts/Dockerfile

The FTS package is not included in Git because of its size.

The current deployment has been verified locally on macOS
using Docker Desktop and an AMD64 SQL Server container.

Reproducibility on another computer has not yet been verified.

## 3. Environment Variables

Set the SQL Server SA password:

    read -s 'MSSQL_PASSWORD?SQL Server SA password: '
    echo
    export MSSQL_PASSWORD

Use a strong password.

Do not commit credentials.

## 4. Build SQL Server Image

The custom FTS Docker image requires:

    deployment/sqlserver-fts/mssql-server-fts.deb

Build the image:

    docker build \
      -t hybrid-sqlserver2025-fts:test \
      deployment/sqlserver-fts

The FTS package must be compatible with the SQL Server
version used by the Dockerfile.

## 5. Start SQL Server

From the repository root:

    docker compose \
      -f deployment/sqlserver-demo/compose.yaml \
      up -d --no-build

The demo SQL Server listens on:

    127.0.0.1:14336

Database name:

    HybridRetrieval

## 6. Install Python Dependencies

Create and activate a virtual environment:

    python3 -m venv .venv-sqlserver

    source .venv-sqlserver/bin/activate

Install dependencies:

    pip install -r requirements-sqlserver.txt

## 7. Initialize Database

From the repository root:

    python deployment/sqlserver-demo/setup.py

The command above performs a dry run.

To initialize a fresh database:

    python deployment/sqlserver-demo/setup.py --apply

The script creates:

- Database schema
- Views
- Triggers
- Full-Text Catalog
- Full-Text Index

The setup script refuses to modify an existing
HybridRetrieval database.

## 8. Import BGE Demo Documents

Run:

    MSSQL_SERVER='127.0.0.1,14336' \
    EMBEDDING_MODEL='BAAI/bge-small-en-v1.5' \
    python scripts/sqlserver/import_demo_documents.py

Expected:

    Inserted: 30
    Skipped: 0
    DEMO IMPORT: PASS

## 9. Start FastAPI

Run:

    MSSQL_SERVER='127.0.0.1,14336' \
    MSSQL_DATABASE='HybridRetrieval' \
    EMBEDDING_MODEL='BAAI/bge-small-en-v1.5' \
    python -m uvicorn backend.api.sqlserver_main:app \
      --host 127.0.0.1 \
      --port 8002

Keep this terminal running.

The embedding model must match the model used during import.

## 10. Start React

Open another terminal:

    cd frontend

    cp .env.sqlserver.example .env.sqlserver

    npm install

    VITE_SQLSERVER_PROXY_TARGET='http://127.0.0.1:8002' \
    npm run dev -- \
      --mode sqlserver \
      --host 127.0.0.1 \
      --port 5174 \
      --strictPort

Open:

    http://127.0.0.1:5174

Available pages:

- Search
- Documents
- Statistics

## 11. Verify Deployment

With SQL Server and FastAPI running:

    python deployment/sqlserver-demo/verify.py

Expected:

    RESULT: 11 PASS / 0 FAIL
    SQL SERVER DEMO: PASS

The verification script checks:

- SQL Server 2025
- Full-Text Search
- Documents
- Chunks
- Embeddings
- Full-Text Index
- Lexical Search
- Vector Search
- Hybrid Search
- Statistics APIs

Search requests may create search-history records.

## 12. Retrieval Methods

Lexical retrieval:

    SQL Server Full-Text Search

Dense retrieval:

    BGE-small-en-v1.5
    + SQL Server VECTOR_DISTANCE

Hybrid retrieval:

    Lexical candidates
    + Dense candidates
    + Weighted RRF

The current API retains the legacy parameter name
`postgresql_fts` for compatibility. In SQL Server mode,
this selects SQL Server Full-Text Search.

## 13. Known Limitations

- The demo contains 30 sample documents.
- FiQA benchmark data is not required for the live demo.
- The SQL Server FTS package is not bundled in Git.
- The deployment has only been verified on the
  development machine.
- This is an educational demo, not a production deployment.
- The verification script assumes a fresh demo dataset
  containing exactly 30 documents and 30 chunks.
- The verification script uses the local SQL Server
  port 14336 and FastAPI port 8002.
- The API uses SA credentials for local development.
  Production deployments should use restricted accounts.

## 14. Stop Services

Stop FastAPI and Vite using Ctrl+C.

Stop SQL Server:

    docker compose \
      -f deployment/sqlserver-demo/compose.yaml \
      down

This preserves the Docker volume.

Do not use `down -v` unless you intentionally want
to delete the demo database volume.
