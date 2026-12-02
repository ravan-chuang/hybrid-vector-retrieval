import os
import time
import uuid

import pyodbc

from backend.api.services.sqlserver_fts import fulltext_search
from backend.api.services.sqlserver_vector import vector_search
from backend.api.services.sqlserver_hybrid_retrieval import hybrid_search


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


def insert_document(cursor, title, chunks):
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

    for chunk_index, (content, vector) in enumerate(chunks):
        cursor.execute(
            """
            INSERT INTO dbo.document_chunks (
                document_id,
                chunk_index,
                content,
                embedding
            )
            VALUES (?, ?, ?, CAST(? AS VECTOR(384)))
            """,
            document_id,
            chunk_index,
            content,
            vector,
        )

    return document_id


def main():
    conn = pyodbc.connect(CONNECTION_STRING, autocommit=False)

    created_ids = []
    marker = "hybridtest" + uuid.uuid4().hex[:12]

    try:
        cursor = conn.cursor()

        # 文件 A 有兩個 Chunk，用來測試文件層級去重。
        doc_a = insert_document(
            cursor,
            f"{marker} Document A",
            [
                (
                    f"{marker} keyword hybrid retrieval",
                    make_vector(1.0, 0.0),
                ),
                (
                    f"{marker} keyword vector database",
                    make_vector(0.9, 0.1),
                ),
            ],
        )
        created_ids.append(doc_a)

        doc_b = insert_document(
            cursor,
            f"{marker} Document B",
            [
                (
                    f"{marker} keyword full text search",
                    make_vector(0.8, 0.6),
                ),
            ],
        )
        created_ids.append(doc_b)

        doc_c = insert_document(
            cursor,
            f"{marker} Document C",
            [
                (
                    f"{marker} neural semantic embeddings",
                    make_vector(0.0, 1.0),
                ),
            ],
        )
        created_ids.append(doc_c)

        conn.commit()
        print("TEST DATA INSERT: PASS")

        # FTS 索引非同步更新，等待測試文件可被搜尋。
        deadline = time.monotonic() + 90

        while time.monotonic() < deadline:
            lexical = fulltext_search(
                cursor,
                query=marker,
                limit=20,
            )

            found_ids = {item.document_id for item in lexical}

            if set(created_ids).issubset(found_ids):
                break

            time.sleep(2)
        else:
            raise RuntimeError(
                "FTS indexing timeout."
            )

        print("FTS INDEX POPULATION: PASS")

        query_vector = make_vector(1.0, 0.0)

        lexical = fulltext_search(
            cursor,
            query="keyword",
            limit=20,
        )

        vector = vector_search(
            cursor,
            vector=query_vector,
            limit=20,
        )

        # 每個檢索來源都只能有一筆同 document_id。
        assert len({x.document_id for x in lexical}) == len(lexical)
        assert len({x.document_id for x in vector}) == len(vector)

        print("DOCUMENT-LEVEL DEDUPLICATION: PASS")

        results = hybrid_search(
            cursor,
            query="keyword",
            vector=query_vector,
            limit=10,
            candidate_limit=20,
            lexical_weight=0.4,
            vector_weight=0.6,
        )

        result_ids = [row["document_id"] for row in results]

        assert len(result_ids) == len(set(result_ids))
        assert doc_a in result_ids
        assert doc_b in result_ids

        print("HYBRID RETRIEVAL: PASS")

        print("\n=== HYBRID RESULTS ===")

        for row in results:
            print(
                f"document_id={row['document_id']} | "
                f"rrf={row['rrf_score']:.8f} | "
                f"lexical_rank={row['lexical_rank']} | "
                f"vector_rank={row['vector_rank']}"
            )

        print("\nALL HYBRID TESTS PASSED")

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
            print("TEST DATA CLEANUP: PASS")

        finally:
            conn.close()


if __name__ == "__main__":
    main()
