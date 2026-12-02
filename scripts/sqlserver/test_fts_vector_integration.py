import os
import time

import pyodbc


SERVER = "127.0.0.1,14334"
DATABASE = "HybridRetrieval"

CONNECTION_STRING = (
    "DRIVER={ODBC Driver 18 for SQL Server};"
    f"SERVER={SERVER};"
    f"DATABASE={DATABASE};"
    "UID=sa;"
    f"PWD={os.environ['MSSQL_PASSWORD']};"
    "Encrypt=yes;"
    "TrustServerCertificate=yes;"
    "Connection Timeout=15;"
)


def make_vector(first, second):
    values = [first, second] + [0.0] * 382
    return "[" + ",".join(str(x) for x in values) + "]"


def main():
    conn = pyodbc.connect(
        CONNECTION_STRING,
        autocommit=False,
    )

    created_ids = []

    try:
        cur = conn.cursor()

        # 避免 AFTER INSERT trigger 與 OUTPUT INSERTED 衝突。
        documents = [
            (
                "Hybrid Retrieval",
                "Hybrid retrieval combines keyword and vector search.",
                make_vector(1.0, 0.0),
            ),
            (
                "Keyword Retrieval",
                "Keyword search uses full text indexing.",
                make_vector(0.8, 0.6),
            ),
            (
                "Neural Embeddings",
                "Dense embeddings represent semantic similarity.",
                make_vector(0.0, 1.0),
            ),
        ]

        for title, content, vector in documents:
            cur.execute("""
                SET NOCOUNT ON;

                INSERT INTO dbo.documents (title)
                VALUES (?);

                SELECT CAST(SCOPE_IDENTITY() AS BIGINT);
            """, title)

            document_id = int(cur.fetchone()[0])
            created_ids.append(document_id)

            cur.execute("""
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
                    CAST(? AS VECTOR(384))
                )
            """, document_id, content, vector)

        conn.commit()
        print("TEST DOCUMENTS: PASS")

        # 等待 FTS 非同步索引。
        deadline = time.monotonic() + 90
        lexical_rows = []

        while time.monotonic() < deadline:
            cur.execute("""
                SELECT
                    c.document_id,
                    c.content,
                    ft.[RANK]
                FROM CONTAINSTABLE(
                    dbo.document_chunks,
                    content,
                    '"keyword"'
                ) AS ft
                JOIN dbo.document_chunks AS c
                    ON c.chunk_id = ft.[KEY]
                ORDER BY ft.[RANK] DESC
            """)

            lexical_rows = cur.fetchall()

            lexical_ids = {
                int(row[0])
                for row in lexical_rows
            }

            if set(created_ids[:2]).issubset(lexical_ids):
                break

            time.sleep(2)
        else:
            raise RuntimeError(
                "FTS did not index the expected documents."
            )

        print("LEXICAL SEARCH: PASS")

        query_vector = make_vector(1.0, 0.0)

        cur.execute("""
            SELECT TOP (3)
                c.document_id,
                c.content,
                VECTOR_DISTANCE(
                    'cosine',
                    c.embedding,
                    CAST(? AS VECTOR(384))
                ) AS distance
            FROM dbo.document_chunks AS c
            WHERE c.embedding IS NOT NULL
            ORDER BY distance ASC
        """, query_vector)

        vector_rows = cur.fetchall()

        vector_ids = [
            int(row[0])
            for row in vector_rows
        ]

        assert vector_ids[0] == created_ids[0], (
            "Unexpected top vector result."
        )

        print("VECTOR SEARCH: PASS")

        lexical_ids = {
            int(row[0])
            for row in lexical_rows
        }

        assert created_ids[0] in lexical_ids
        assert created_ids[0] in vector_ids

        print("SHARED DOCUMENT ID: PASS")

        print("\n=== LEXICAL RESULTS ===")
        for row in lexical_rows:
            print(
                f"document_id={row[0]}, "
                f"rank={row[2]}, "
                f"content={row[1]}"
            )

        print("\n=== VECTOR RESULTS ===")
        for row in vector_rows:
            print(
                f"document_id={row[0]}, "
                f"distance={row[2]}, "
                f"content={row[1]}"
            )

        print("\nFTS + VECTOR INTEGRATION: PASS")

    finally:
        try:
            conn.rollback()

            cur = conn.cursor()

            for document_id in created_ids:
                cur.execute("""
                    DELETE FROM dbo.documents
                    WHERE document_id = ?
                """, document_id)

            conn.commit()
            print("TEST DOCUMENT CLEANUP: PASS")

        finally:
            conn.close()


if __name__ == "__main__":
    main()
