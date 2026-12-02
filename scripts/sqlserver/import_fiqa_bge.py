import json
import os
import time
from pathlib import Path

import numpy as np
import pyodbc
import torch
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data/fiqa/fiqa/corpus.jsonl"

SERVER = "127.0.0.1,14334"
DATABASE = "HybridRetrievalFiQA"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

BATCH_SIZE = 32
EXPECTED_DOCUMENTS = 57638


def connect():
    password = os.environ.get("MSSQL_PASSWORD")
    if not password:
        raise RuntimeError("MSSQL_PASSWORD is not set")

    return pyodbc.connect(
        "DRIVER={ODBC Driver 18 for SQL Server};"
        f"SERVER={SERVER};"
        f"DATABASE={DATABASE};"
        "UID=sa;"
        f"PWD={{{password}}};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;",
        autocommit=False,
    )


def load_corpus():
    with CORPUS.open(encoding="utf-8") as f:
        documents = [json.loads(line) for line in f]

    if len(documents) != EXPECTED_DOCUMENTS:
        raise RuntimeError(
            f"Unexpected corpus size: {len(documents)}"
        )

    ids = [str(doc["_id"]) for doc in documents]
    if len(set(ids)) != len(ids):
        raise RuntimeError("Duplicate FiQA document IDs")

    return documents


def load_existing(cursor):
    cursor.execute(
        """
        SELECT source
        FROM dbo.documents
        WHERE source LIKE 'fiqa:%'
        """
    )

    return {row[0] for row in cursor.fetchall()}


def vector_literal(vector):
    return json.dumps(
        np.asarray(vector, dtype=np.float32).tolist(),
        separators=(",", ":"),
    )


def main():
    if DATABASE != "HybridRetrievalFiQA":
        raise RuntimeError("Unexpected target database")

    documents = load_corpus()
    print("Corpus documents:", len(documents))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Embedding device:", device)

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    if model.get_embedding_dimension() != 384:
        raise RuntimeError("Embedding dimension mismatch")

    conn = connect()
    cursor = conn.cursor()

    cursor.execute("SELECT DB_NAME()")
    actual_db = cursor.fetchone()[0]
    if actual_db != DATABASE:
        raise RuntimeError(f"Wrong database: {actual_db}")

    existing = load_existing(cursor)

    pending = [
        doc
        for doc in documents
        if f"fiqa:{doc['_id']}" not in existing
    ]

    print("Already imported:", len(documents) - len(pending))
    print("Pending:", len(pending))

    start_time = time.perf_counter()

    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start:start + BATCH_SIZE]

        texts = [
            " ".join(
                part
                for part in [
                    doc.get("title") or "",
                    doc.get("text") or "",
                ]
                if part
            ).strip()
            for doc in batch
        ]

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        try:
            for doc, text, embedding in zip(
                batch, texts, embeddings
            ):
                source = f"fiqa:{doc['_id']}"
                title = (doc.get("title") or "").strip()

                if not title:
                    title = f"FiQA Document {doc['_id']}"

                cursor.execute(
                    """
                    SET NOCOUNT ON;

                    INSERT INTO dbo.documents
                        (title, source)
                    VALUES (?, ?);

                    SELECT CAST(SCOPE_IDENTITY() AS BIGINT);
                    """,
                    title[:500],
                    source,
                )

                while cursor.description is None:
                    if not cursor.nextset():
                        raise RuntimeError(
                            "SCOPE_IDENTITY result set not found"
                        )

                row = cursor.fetchone()

                if row is None or row[0] is None:
                    raise RuntimeError(
                        f"Failed to retrieve document_id: {source}"
                    )

                document_id = int(row[0])

                cursor.execute(
                    """
                    INSERT INTO dbo.document_chunks
                        (
                            document_id,
                            chunk_index,
                            content,
                            embedding
                        )
                    VALUES (
                        ?,
                        0,
                        ?,
                        CAST(CAST(? AS VARCHAR(MAX)) AS VECTOR(384))
                    )
                    """,
                    document_id,
                    text,
                    vector_literal(embedding),
                )

            conn.commit()

        except Exception:
            conn.rollback()
            raise

        completed = start + len(batch)
        elapsed = time.perf_counter() - start_time
        rate = completed / elapsed if elapsed else 0

        print(
            f"Imported {completed:,}/{len(pending):,} "
            f"({rate:.1f} docs/s)",
            flush=True,
        )

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM dbo.documents
        WHERE source LIKE 'fiqa:%'
        """
    )
    document_count = cursor.fetchone()[0]

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM dbo.document_chunks AS c
        JOIN dbo.documents AS d
            ON d.document_id = c.document_id
        WHERE d.source LIKE 'fiqa:%'
        """
    )
    chunk_count = cursor.fetchone()[0]

    print("\n=== FINAL VALIDATION ===")
    print("Documents:", document_count)
    print("Chunks:", chunk_count)

    if document_count != EXPECTED_DOCUMENTS:
        raise RuntimeError("Document count mismatch")

    if chunk_count != EXPECTED_DOCUMENTS:
        raise RuntimeError("Chunk count mismatch")

    print("FIQA BGE IMPORT: PASS")

    conn.close()


if __name__ == "__main__":
    main()
