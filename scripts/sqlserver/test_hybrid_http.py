import json
import os
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pyodbc
from sentence_transformers import SentenceTransformer


SERVER = os.getenv("MSSQL_SERVER", "127.0.0.1,14334")
DATABASE = os.getenv("MSSQL_DATABASE", "HybridRetrieval")
API_URL = "http://127.0.0.1:8001/search/hybrid"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CONNECTION_STRING = (
    "DRIVER={ODBC Driver 18 for SQL Server};"
    f"SERVER={SERVER};"
    f"DATABASE={DATABASE};"
    "UID=sa;"
    f"PWD={{{os.environ['MSSQL_PASSWORD']}}};"
    "Encrypt=yes;"
    "TrustServerCertificate=yes;"
    "Connection Timeout=15;"
)


def to_vector(values):
    return "[" + ",".join(
        str(float(value))
        for value in values
    ) + "]"


def insert_document(cursor, title, content, embedding):
    cursor.execute(
        """
        SET NOCOUNT ON;

        INSERT INTO dbo.documents (title)
        VALUES (?);

        SELECT CAST(SCOPE_IDENTITY() AS BIGINT);
        """,
        title,
    )

    document_id = int(cursor.fetchone()[0])

    cursor.execute(
        """
        INSERT INTO dbo.document_chunks (
            document_id,
            chunk_index,
            content,
            embedding
        )
        VALUES (
            ?,
            0,
            ?,
            CAST(
                CAST(? AS VARCHAR(MAX))
                AS VECTOR(384)
            )
        )
        """,
        document_id,
        content,
        to_vector(embedding),
    )

    return document_id


def search_api(query, top_k=10, candidate_k=50):
    payload = {
        "query": query,
        "corpus": "application",
        "top_k": top_k,
        "candidate_k": candidate_k,
        "lexical_weight": 0.4,
        "dense_weight": 0.6,
    }

    request = Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=30) as response:
        status = response.status
        body = json.load(response)

    return status, body


def main():
    marker = "hybride2e" + uuid.uuid4().hex[:12]

    documents = [
        (
            "Hybrid Retrieval",
            f"{marker} Hybrid retrieval combines keyword and semantic vector search.",
        ),
        (
            "Full Text Search",
            f"{marker} Full-text search retrieves documents using keywords.",
        ),
        (
            "Neural Embeddings",
            f"{marker} Neural embeddings represent semantic relationships between texts.",
        ),
        (
            "Database Indexing",
            f"{marker} Database indexing improves search performance.",
        ),
    ]

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    embeddings = model.encode(
        [content for _, content in documents],
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    assert embeddings.shape == (4, 384)
    print("REAL EMBEDDINGS: PASS")

    conn = pyodbc.connect(
        CONNECTION_STRING,
        autocommit=False,
    )

    created_ids = []

    try:
        cursor = conn.cursor()

        for (title, content), embedding in zip(
            documents,
            embeddings,
        ):
            document_id = insert_document(
                cursor,
                title=f"{marker} {title}",
                content=content,
                embedding=embedding,
            )

            created_ids.append(document_id)

        conn.commit()

        print("SQL SERVER DOCUMENT INSERT: PASS")
        print("CREATED DOCUMENT IDS:", created_ids)

        # 等待 FTS 索引完成。
        deadline = time.monotonic() + 90

        while time.monotonic() < deadline:
            cursor.execute(
                """
                SELECT COUNT(DISTINCT c.document_id)
                FROM CONTAINSTABLE(
                    dbo.document_chunks,
                    content,
                    ?
                ) AS ft
                INNER JOIN dbo.document_chunks AS c
                    ON c.chunk_id = ft.[KEY]
                WHERE c.document_id IN (?, ?, ?, ?)
                """,
                f'"{marker}"',
                *created_ids,
            )

            indexed_count = int(cursor.fetchone()[0])

            if indexed_count == len(created_ids):
                break

            time.sleep(2)
        else:
            raise RuntimeError(
                "FTS indexing timeout."
            )

        print("FTS INDEX POPULATION: PASS")

        status, body = search_api(
            query="hybrid retrieval",
            top_k=10,
            candidate_k=50,
        )

        assert status == 200, f"Unexpected HTTP status: {status}"

        print("HTTP 200: PASS")

        assert body["method"] == (
            "sqlserver_fts_exact_vector_weighted_rrf"
        )

        results = body["results"]

        assert results, "Hybrid API returned no results."

        result_ids = [row["document_id"] for row in results]

        assert len(result_ids) == len(set(result_ids)), (
            "Duplicate document IDs detected."
        )

        assert set(created_ids).issubset(set(result_ids)), (
            "Not all test documents were returned."
        )

        print("NON-EMPTY RESULTS: PASS")
        print("DOCUMENT DEDUPLICATION: PASS")

        # 確認 RRF 分數與回傳的排名一致。
        for row in results:
            expected = 0.0

            if row["lexical_rank"] is not None:
                expected += (
                    0.4 / (60 + row["lexical_rank"])
                )

            if row["vector_rank"] is not None:
                expected += (
                    0.6 / (60 + row["vector_rank"])
                )

            assert abs(row["rrf_score"] - expected) < 1e-9, (
                f"RRF mismatch: {row}"
            )

        print("WEIGHTED RRF SCORE: PASS")

        print("\n=== HYBRID HTTP RESULTS ===")

        for row in results:
            print(
                f"document_id={row['document_id']} | "
                f"rrf={row['rrf_score']:.8f} | "
                f"lexical_rank={row['lexical_rank']} | "
                f"vector_rank={row['vector_rank']}"
            )

            print("  content:", row["content"])

        print("\n=== API LATENCY ===")

        for key in (
            "embedding_ms",
            "lexical_ms",
            "vector_ms",
            "fusion_ms",
            "total_ms",
        ):
            print(f"{key}: {body[key]}")

        print("\nHYBRID HTTP END-TO-END: PASS")

    except (HTTPError, URLError) as exc:
        if isinstance(exc, HTTPError):
            print("HTTP ERROR BODY:")
            print(exc.read().decode("utf-8"))

        raise

    finally:
        try:
            conn.rollback()

            cleanup = conn.cursor()

            for document_id in created_ids:
                cleanup.execute(
                    """
                    DELETE FROM dbo.documents
                    WHERE document_id = ?
                    """,
                    document_id,
                )

            conn.commit()

            print("TEST DOCUMENT CLEANUP: PASS")

        finally:
            conn.close()


if __name__ == "__main__":
    main()
