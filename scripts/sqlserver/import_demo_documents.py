import json
import os
from pathlib import Path

import pyodbc
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "examples/sqlserver/demo_documents.json"

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
SOURCE = "sqlserver_demo_v1"


def main():
    password = os.environ.get("MSSQL_PASSWORD")

    if not password:
        raise RuntimeError("MSSQL_PASSWORD is not set.")

    documents = json.loads(DATA_FILE.read_text(encoding="utf-8"))

    print(f"Loaded {len(documents)} demo documents.")

    model = SentenceTransformer(MODEL_NAME)

    texts = [document["content"] for document in documents]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    assert embeddings.shape == (len(documents), 384)

    conn = pyodbc.connect(
        "DRIVER={ODBC Driver 18 for SQL Server};"
        f"SERVER={os.environ.get('MSSQL_SERVER', '127.0.0.1,14333')};"
        "DATABASE=HybridRetrieval;"
        "UID=sa;"
        f"PWD={password};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;",
        timeout=10,
    )

    conn.autocommit = False
    cursor = conn.cursor()

    inserted = 0
    skipped = 0

    try:
        for document, embedding in zip(documents, embeddings):
            title = document["title"]
            content = document["content"]

            cursor.execute(
                """
                SELECT TOP (1) document_id
                FROM dbo.documents
                WHERE source = ? AND title = ?
                """,
                SOURCE,
                title,
            )

            if cursor.fetchone():
                skipped += 1
                continue

            cursor.execute(
                """
                SET NOCOUNT ON;

                DECLARE @inserted_ids TABLE (
                    document_id BIGINT
                );

                INSERT INTO dbo.documents (title, source)
                OUTPUT INSERTED.document_id
                INTO @inserted_ids(document_id)
                VALUES (?, ?);

                SELECT document_id
                FROM @inserted_ids;
                """,
                title,
                SOURCE,
            )

            document_id = int(cursor.fetchone()[0])

            vector = "[" + ",".join(
                str(float(value)) for value in embedding
            ) + "]"

            cursor.execute(
                """
                INSERT INTO dbo.document_chunks
                    (document_id, chunk_index, content, embedding)
                VALUES (
                    ?, 0, ?,
                    CAST(CAST(? AS VARCHAR(MAX)) AS VECTOR(384))
                )
                """,
                document_id,
                content,
                vector,
            )

            inserted += 1

        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()

    print(f"Inserted: {inserted}")
    print(f"Skipped: {skipped}")
    print("DEMO IMPORT: PASS")


if __name__ == "__main__":
    main()
