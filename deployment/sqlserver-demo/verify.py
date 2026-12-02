import os
import sys

import pyodbc
import requests


SERVER = "127.0.0.1,14336"
DATABASE = "HybridRetrieval"
API_BASE = os.getenv(
    "SQLSERVER_DEMO_API_BASE",
    "http://127.0.0.1:8002",
)

passed = 0
failed = 0


def check(name, fn):
    global passed, failed

    try:
        fn()
        passed += 1
        print(f"[PASS] {name}")

    except Exception as exc:
        failed += 1
        print(f"[FAIL] {name}: {exc}")


def connect():
    password = os.environ["MSSQL_PASSWORD"]

    return pyodbc.connect(
        "DRIVER={ODBC Driver 18 for SQL Server};"
        f"SERVER={SERVER};"
        f"DATABASE={DATABASE};"
        "UID=sa;"
        f"PWD={password};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;",
        timeout=10,
    )


def check_database():
    with connect() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                CONVERT(VARCHAR(100), SERVERPROPERTY('ProductVersion')),
                CONVERT(INT, SERVERPROPERTY('IsFullTextInstalled'))
        """)

        version, fts = cursor.fetchone()

        assert version.startswith("17.")
        assert fts == 1


def check_documents():
    with connect() as conn:
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM dbo.documents")
        assert cursor.fetchone()[0] == 30


def check_chunks():
    with connect() as conn:
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM dbo.document_chunks")
        assert cursor.fetchone()[0] == 30


def check_embeddings():
    with connect() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT COUNT(*)
            FROM dbo.document_chunks
            WHERE embedding IS NOT NULL
        """)

        assert cursor.fetchone()[0] == 30


def check_fulltext():
    with connect() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT COUNT(*)
            FROM sys.fulltext_indexes
            WHERE object_id = OBJECT_ID(N'dbo.document_chunks')
              AND is_enabled = 1
        """)

        assert cursor.fetchone()[0] == 1


PAYLOAD = {
    "query": "machine learning",
    "corpus": "application",
    "lexical_backend": "postgresql_fts",
    "top_k": 5,
    "candidate_k": 20,
    "rrf_k": 60,
    "lexical_weight": 0.5,
    "dense_weight": 0.5,
}


def check_search(mode):
    response = requests.post(
        f"{API_BASE}/search/{mode}",
        json=PAYLOAD,
        timeout=60,
    )

    response.raise_for_status()

    data = response.json()

    assert isinstance(data.get("results"), list)
    assert len(data["results"]) > 0


def check_statistics(path):
    response = requests.get(
        f"{API_BASE}{path}",
        timeout=15,
    )

    response.raise_for_status()


def main():
    if not os.getenv("MSSQL_PASSWORD"):
        print("MSSQL_PASSWORD is required.")
        sys.exit(2)

    print("=== SQL SERVER DEMO VERIFICATION ===")
    print("SQL Server:", SERVER)
    print("Database:", DATABASE)
    print("API:", API_BASE)
    print()

    check("SQL Server 2025 + FTS", check_database)
    check("30 documents", check_documents)
    check("30 chunks", check_chunks)
    check("30 embeddings", check_embeddings)
    check("Full-Text Index", check_fulltext)

    for mode in ["lexical", "vector", "hybrid"]:
        check(
            f"{mode.title()} Search",
            lambda mode=mode: check_search(mode),
        )

    for path in [
        "/statistics/overview",
        "/statistics/history",
        "/statistics/audit",
    ]:
        check(
            path,
            lambda path=path: check_statistics(path),
        )

    print()
    print(f"RESULT: {passed} PASS / {failed} FAIL")

    if failed:
        sys.exit(1)

    print("SQL SERVER DEMO: PASS")


if __name__ == "__main__":
    main()
