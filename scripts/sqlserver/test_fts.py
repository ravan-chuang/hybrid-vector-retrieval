import os
import time

import pyodbc


PASSWORD = os.environ["MSSQL_PASSWORD"]

CONNECTION_STRING = (
    "DRIVER={ODBC Driver 18 for SQL Server};"
    "SERVER=127.0.0.1,14334;"
    "DATABASE=master;"
    "UID=sa;"
    f"PWD={PASSWORD};"
    "Encrypt=yes;"
    "TrustServerCertificate=yes;"
    "Connection Timeout=15;"
)


def main():
    # FTS 測試使用獨立資料庫，不影響 HybridRetrieval。
    conn = pyodbc.connect(CONNECTION_STRING, autocommit=True)

    try:
        cur = conn.cursor()

        cur.execute("""
            SELECT CAST(
                SERVERPROPERTY('IsFullTextInstalled')
                AS INT
            )
        """)

        assert cur.fetchone()[0] == 1
        print("FTS INSTALLED: PASS")

        cur.execute("""
            IF DB_ID(N'HybridFTSTest') IS NULL
                CREATE DATABASE HybridFTSTest
        """)

        cur.execute("USE HybridFTSTest")

        # 建立具有固定主鍵名稱的測試資料表。
        cur.execute("""
            IF OBJECT_ID(N'dbo.documents', N'U') IS NULL
            BEGIN
                CREATE TABLE dbo.documents (
                    document_id INT IDENTITY(1,1) NOT NULL,
                    content NVARCHAR(1000) NOT NULL,
                    CONSTRAINT PK_fts_documents
                        PRIMARY KEY (document_id)
                )
            END
        """)

        # 僅清除專用測試資料表。
        cur.execute("DELETE FROM dbo.documents")

        cur.execute("""
            INSERT INTO dbo.documents (content)
            VALUES
                (N'Hybrid retrieval combines keyword search and vector search.'),
                (N'Full text search supports keyword retrieval.'),
                (N'Neural networks generate dense vector embeddings.')
        """)

        cur.execute("""
            IF NOT EXISTS (
                SELECT 1
                FROM sys.fulltext_catalogs
                WHERE name = N'hybrid_ft_catalog'
            )
                CREATE FULLTEXT CATALOG hybrid_ft_catalog
        """)

        print("FTS CATALOG: PASS")

        cur.execute("""
            IF NOT EXISTS (
                SELECT 1
                FROM sys.fulltext_indexes
                WHERE object_id = OBJECT_ID(N'dbo.documents')
            )
            BEGIN
                CREATE FULLTEXT INDEX
                ON dbo.documents (
                    content LANGUAGE 1033
                )
                KEY INDEX PK_fts_documents
                ON hybrid_ft_catalog
                WITH CHANGE_TRACKING AUTO
            END
        """)

        print("FTS INDEX: PASS")

        # Full-Text Index population is asynchronous.
        # Poll for the expected indexed rows.
        deadline = time.monotonic() + 90

        while time.monotonic() < deadline:
            cur.execute("""
                SELECT
                    d.document_id,
                    d.content,
                    ft.[RANK]
                FROM CONTAINSTABLE(
                    dbo.documents,
                    content,
                    '"keyword"'
                ) AS ft
                JOIN dbo.documents AS d
                    ON d.document_id = ft.[KEY]
                ORDER BY ft.[RANK] DESC
            """)

            rows = cur.fetchall()

            if len(rows) >= 2:
                break

            time.sleep(2)
        else:
            raise RuntimeError(
                "FTS index population did not finish within 90 seconds."
            )

        print("FTS QUERY: PASS")
        print()
        print("=== Search Results ===")

        for document_id, content, rank in rows:
            print(
                f"ID={document_id} | "
                f"RANK={rank} | "
                f"{content}"
            )

        print()
        print("ALL FTS TESTS PASSED")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
