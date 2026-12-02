import json
import os
import time
import uuid
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pyodbc


BASE_URL = "http://127.0.0.1:8001"

# SQL Server FTS 適合使用可分詞的英文單字。
# 每次執行都產生新的關鍵字，避免與既有資料衝突。
RUN_ID = uuid.uuid4().hex[:12]
OLD_TERM = "oldmarker" + RUN_ID
NEW_TERM = "newmarker" + RUN_ID

POLL_INTERVAL = 0.5
POLL_TIMEOUT = 30


def api(method, path, payload=None):
    data = (
        None
        if payload is None
        else json.dumps(payload).encode("utf-8")
    )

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
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"{method} {path}: HTTP {exc.code}: {body}"
        ) from exc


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


def search_ids(term):
    result = api(
        "POST",
        "/search/lexical",
        {
            "query": term,
            "top_k": 100,
        },
    )

    return {
        int(row["document_id"])
        for row in result["results"]
    }


def wait_for(term, document_id, should_exist, label):
    deadline = time.monotonic() + POLL_TIMEOUT
    attempts = 0

    while True:
        attempts += 1
        ids = search_ids(term)
        exists = document_id in ids

        if exists == should_exist:
            print(
                f"{label}: PASS "
                f"(attempts={attempts})"
            )
            return

        if time.monotonic() >= deadline:
            raise AssertionError(
                f"{label}: TIMEOUT after {attempts} attempts; "
                f"term={term}; "
                f"document_id={document_id}; "
                f"expected_present={should_exist}; "
                f"actual_present={exists}"
            )

        time.sleep(POLL_INTERVAL)


def verify_deleted(document_id):
    with database() as conn:
        cur = conn.cursor()

        cur.execute(
            """
            SELECT COUNT(*)
            FROM dbo.documents
            WHERE document_id = ?
            """,
            document_id,
        )
        documents = cur.fetchone()[0]

        cur.execute(
            """
            SELECT COUNT(*)
            FROM dbo.document_chunks
            WHERE document_id = ?
            """,
            document_id,
        )
        chunks = cur.fetchone()[0]

        assert documents == 0, (
            f"Document still exists: {documents}"
        )
        assert chunks == 0, (
            f"Chunks still exist: {chunks}"
        )

    print("DATABASE CLEANUP: PASS")


def main():
    document_id = None
    deleted = False

    print("FTS CONSISTENCY TEST")
    print("=" * 60)
    print(f"Old keyword: {OLD_TERM}")
    print(f"New keyword: {NEW_TERM}")

    try:
        print("\n[1] CREATE DOCUMENT")

        created = api(
            "POST",
            "/documents",
            {
                "title": f"FTS Consistency Test {RUN_ID}",
                "content": (
                    f"This temporary document contains "
                    f"the keyword {OLD_TERM} for testing."
                ),
                "source": f"fts_test_{RUN_ID}",
            },
        )

        document_id = int(created["document_id"])

        print(f"Created document_id={document_id}")

        print("\n[2] VERIFY INITIAL FTS INDEX")

        wait_for(
            OLD_TERM,
            document_id,
            True,
            "INITIAL INDEX",
        )

        print("\n[3] UPDATE DOCUMENT")

        updated = api(
            "PUT",
            f"/documents/{document_id}",
            {
                "content": (
                    f"This updated document contains "
                    f"the keyword {NEW_TERM} instead."
                )
            },
        )

        assert NEW_TERM in updated["content"]
        assert OLD_TERM not in updated["content"]

        print("DOCUMENT UPDATE: PASS")

        print("\n[4] VERIFY UPDATED FTS INDEX")

        wait_for(
            NEW_TERM,
            document_id,
            True,
            "NEW KEYWORD",
        )

        wait_for(
            OLD_TERM,
            document_id,
            False,
            "OLD KEYWORD REMOVAL",
        )

        print("\n[5] DELETE DOCUMENT")

        response = api(
            "DELETE",
            f"/documents/{document_id}",
        )

        assert response["deleted"] is True

        deleted = True

        print("DOCUMENT DELETE: PASS")

        print("\n[6] VERIFY FTS DELETION")

        wait_for(
            NEW_TERM,
            document_id,
            False,
            "DELETED DOCUMENT REMOVAL",
        )

        verify_deleted(document_id)

        print("\n" + "=" * 60)
        print("ALL FTS CONSISTENCY TESTS: PASS")

    finally:
        if document_id is not None and not deleted:
            print("\nCleaning up temporary document...")

            try:
                api(
                    "DELETE",
                    f"/documents/{document_id}",
                )
                print("Cleanup request: PASS")
            except Exception as exc:
                print(f"Cleanup failed: {exc}")
                print(
                    "Manual cleanup may be required "
                    f"for document_id={document_id}"
                )


if __name__ == "__main__":
    main()
