import os
import json
import uuid

import numpy as np
import pyodbc
import requests

BASE_URL = "http://127.0.0.1:5174"

token = uuid.uuid4().hex[:12]
source = f"embedding_test_{token}"

conn = pyodbc.connect(
    "DRIVER={ODBC Driver 18 for SQL Server};"
    "SERVER=127.0.0.1,14336;"
    "DATABASE=HybridRetrieval;"
    "UID=sa;"
    f"PWD={os.environ['MSSQL_PASSWORD']};"
    "Encrypt=yes;"
    "TrustServerCertificate=yes;",
    timeout=10,
    autocommit=True,
)

cursor = conn.cursor()
session = requests.Session()

document_id = None
baseline_ids = set()
checks = {}


def api(method, path, **kwargs):
    response = session.request(
        method,
        BASE_URL + path,
        timeout=60,
        **kwargs,
    )
    response.raise_for_status()
    return response.json()


def snapshot(doc_id):
    cursor.execute("""
        SELECT content,
               CAST(embedding AS NVARCHAR(MAX))
        FROM dbo.document_chunks
        WHERE document_id = ?
        ORDER BY chunk_index
    """, doc_id)

    rows = cursor.fetchall()

    if len(rows) != 1:
        raise RuntimeError(
            f"Expected one chunk, found {len(rows)}"
        )

    if rows[0][1] is None:
        raise RuntimeError("Embedding is NULL")

    return (
        rows[0][0],
        np.asarray(
            json.loads(rows[0][1]),
            dtype=np.float64,
        ),
    )


def current_ids():
    cursor.execute("""
        SELECT document_id FROM dbo.documents
    """)
    return {row[0] for row in cursor.fetchall()}


old_content = (
    "Distributed databases use consensus protocols "
    "and replication to provide fault tolerance."
)

new_content = (
    "Marine biology studies coral reefs, "
    "ocean ecosystems and aquatic organisms."
)

print("=== EMBEDDING CONSISTENCY VERIFICATION ===")

try:
    baseline_ids = current_ids()

    if len(baseline_ids) != 30:
        raise RuntimeError(
            "Expected 30 baseline documents"
        )

    created = api(
        "POST",
        "/documents",
        json={
            "title": f"Embedding Test {token}",
            "content": old_content,
            "source": source,
        },
    )

    new_id = created["document_id"]

    if new_id in baseline_ids:
        raise RuntimeError("Unexpected existing ID")

    document_id = new_id

    before_text, before = snapshot(document_id)

    api(
        "PUT",
        f"/documents/{document_id}",
        json={"content": new_content},
    )

    after_text, after = snapshot(document_id)

    checks["Original content stored"] = (
        before_text == old_content
    )

    checks["Updated content stored"] = (
        after_text == new_content
    )

    checks["Original embedding dimension"] = (
        before.shape == (384,)
    )

    checks["Updated embedding dimension"] = (
        after.shape == (384,)
    )

    checks["Finite embedding values"] = bool(
        np.isfinite(before).all()
        and np.isfinite(after).all()
    )

    norm_before = np.linalg.norm(before)
    norm_after = np.linalg.norm(after)

    checks["Original normalized embedding"] = bool(
        np.isclose(norm_before, 1.0, atol=1e-4)
    )

    checks["Updated normalized embedding"] = bool(
        np.isclose(norm_after, 1.0, atol=1e-4)
    )

    cosine = float(
        np.dot(before, after)
        / (norm_before * norm_after)
    )

    difference = float(
        np.linalg.norm(before - after)
    )

    checks["Embedding changed after update"] = bool(
        difference > 1e-4
    )

    checks["Distinct semantic embeddings"] = (
        cosine < 0.9999
    )

    print(f"Document ID: {document_id}")
    print(f"Before dimension: {before.size}")
    print(f"After dimension: {after.size}")
    print(f"Before L2 norm: {norm_before:.8f}")
    print(f"After L2 norm: {norm_after:.8f}")
    print(f"Cosine similarity: {cosine:.8f}")
    print(f"L2 difference: {difference:.8f}")

except Exception as exc:
    checks["Execution completed"] = False
    print(f"[ERROR] {exc}")

finally:
    if document_id is not None:
        try:
            cursor.execute("""
                SELECT source
                FROM dbo.documents
                WHERE document_id = ?
            """, document_id)

            row = cursor.fetchone()

            if row is not None:
                if row[0] != source:
                    raise RuntimeError(
                        "Cleanup ownership mismatch"
                    )

                response = session.delete(
                    BASE_URL + f"/documents/{document_id}",
                    timeout=60,
                )
                response.raise_for_status()

            cursor.execute("""
                SELECT COUNT(*)
                FROM dbo.document_chunks
                WHERE document_id = ?
            """, document_id)

            checks["Test chunks removed"] = (
                cursor.fetchone()[0] == 0
            )

        except Exception as exc:
            checks["Cleanup successful"] = False
            print(f"[CLEANUP ERROR] {exc}")

    checks["Original documents preserved"] = (
        len(baseline_ids) == 30
        and current_ids() == baseline_ids
    )

    conn.close()
    session.close()

print("\n=== VERIFICATION RESULTS ===")

for name, ok in checks.items():
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")

passed = sum(checks.values())
failed = len(checks) - passed

print(f"\nRESULT: {passed} PASS / {failed} FAIL")

raise SystemExit(0 if failed == 0 else 1)
