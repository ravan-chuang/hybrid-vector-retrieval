import json
import os
import time
import uuid
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pyodbc

BASE_URL = "http://127.0.0.1:8001"
TEST_ID = uuid.uuid4().hex[:12]
TEST_SOURCE = f"crud_test_{TEST_ID}"


def api(method, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()

    request = Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )

    try:
        with urlopen(request, timeout=60) as response:
            body = response.read()
            return json.loads(body) if body else None
    except HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode()}")
        raise


def database():
    password = os.environ.get("MSSQL_PASSWORD")
    if not password:
        raise RuntimeError("MSSQL_PASSWORD is not set.")

    return pyodbc.connect(
        "DRIVER={ODBC Driver 18 for SQL Server};"
        "SERVER=127.0.0.1,14334;"
        "DATABASE=HybridRetrieval;"
        "UID=sa;"
        f"PWD={password};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;",
        timeout=10,
    )


def get_counts(document_id):
    with database() as conn:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT COUNT(*) FROM dbo.documents WHERE document_id = ?",
            document_id,
        )
        documents = cursor.fetchone()[0]

        cursor.execute(
            "SELECT COUNT(*) FROM dbo.document_chunks WHERE document_id = ?",
            document_id,
        )
        chunks = cursor.fetchone()[0]

        cursor.execute(
            "SELECT COUNT(*) FROM dbo.document_tags WHERE document_id = ?",
            document_id,
        )
        tags = cursor.fetchone()[0]

        return documents, chunks, tags


def get_vector_state(document_id):
    with database() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT
                content,
                CAST(embedding AS VARCHAR(MAX))
            FROM dbo.document_chunks
            WHERE document_id = ?
              AND chunk_index = 0
            """,
            document_id,
        )
        row = cursor.fetchone()
        return (row[0], row[1]) if row else None


def main():
    document_id = None
    deleted = False

    original_content = (
        f"Temporary retrieval database integration test {TEST_ID}. "
        "This document describes semantic vector retrieval."
    )

    updated_content = (
        f"Updated retrieval database integration test {TEST_ID}. "
        "This document describes distributed database replication."
    )

    try:
        print("\n[1] CREATE")

        created = api(
            "POST",
            "/documents",
            {
                "title": f"CRUD Test {TEST_ID}",
                "content": original_content,
                "source": TEST_SOURCE,
                "author": "Integration Test",
                "publication_year": 2026,
            },
        )

        document_id = created["document_id"]
        assert created["content"] == original_content
        assert created["source"] == TEST_SOURCE

        print(f"Created document_id={document_id}")

        print("\n[2] READ")

        fetched = api("GET", f"/documents/{document_id}")

        assert fetched["document_id"] == document_id
        assert fetched["content"] == original_content
        assert fetched["title"] == created["title"]

        assert get_counts(document_id) == (1, 1, 0)

        before = get_vector_state(document_id)
        assert before is not None
        assert before[0] == original_content
        assert before[1] is not None

        print("READ: PASS")
        print("Initial embedding: PRESENT")

        print("\n[3] UPDATE")

        updated = api(
            "PUT",
            f"/documents/{document_id}",
            {
                "title": f"CRUD Updated {TEST_ID}",
                "content": updated_content,
            },
        )

        assert updated["content"] == updated_content

        after = get_vector_state(document_id)

        assert after is not None
        assert after[0] == updated_content
        assert after[1] is not None
        assert before[1] != after[1], "Embedding did not change"

        print("UPDATE: PASS")
        print("Embedding changed: YES")

        print("\n[4] VECTOR SEARCH")

        vector_result = api(
            "POST",
            "/search/vector",
            {
                "query": updated_content,
                "top_k": 30,
            },
        )

        ids = {
            row["document_id"]
            for row in vector_result["results"]
        }

        assert document_id in ids, (
            "Updated document missing from vector results"
        )

        print("VECTOR SEARCH: PASS")

        print("\n[5] TAG")

        tag = api(
            "POST",
            f"/documents/{document_id}/tags",
            {"name": f"crud-test-{TEST_ID}"},
        )

        tag_id = tag["tag_id"]

        tags = api("GET", f"/documents/{document_id}/tags")

        assert any(item["tag_id"] == tag_id for item in tags)
        assert get_counts(document_id) == (1, 1, 1)

        print("TAG: PASS")

        print("\n[6] DELETE")

        response = api("DELETE", f"/documents/{document_id}")

        assert response["deleted"] is True
        deleted = True

        assert get_counts(document_id) == (0, 0, 0)

        print("DELETE: PASS")
        print("CASCADE DELETE: PASS")

        print("\nALL CRUD TESTS: PASS")

    finally:
        if document_id is not None and not deleted:
            print("\nCleaning up temporary test document...")

            try:
                api("DELETE", f"/documents/{document_id}")
                print("Cleanup: PASS")
            except Exception as exc:
                print(f"Cleanup failed: {exc}")
                print(f"Manual cleanup may be required for ID {document_id}")


if __name__ == "__main__":
    main()
