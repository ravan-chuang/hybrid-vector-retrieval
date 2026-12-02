import os
import sys
from unittest.mock import patch

import pyodbc

from backend.api.database import create_connection_pool
from backend.api.routers import documents
from backend.api.schemas.documents import DocumentCreate, DocumentUpdate


class FakeModel:
    def encode(self, content, **kwargs):
        import numpy as np

        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return vector


def main():
    if not os.getenv("MSSQL_PASSWORD"):
        raise RuntimeError("MSSQL_PASSWORD is not set.")

    pool = create_connection_pool()

    try:
        with (
            patch.object(documents.runtime, "get_db_pool", return_value=pool),
            patch.object(documents.runtime, "get_model", return_value=FakeModel()),
        ):
            created = documents.create_document(
                DocumentCreate(
                    title="SQL Server CRUD Test",
                    content="This is a SQL Server integration test.",
                    author="Integration Test",
                )
            )

            document_id = created.document_id
            print("CREATE:", document_id)

            fetched = documents.get_document(document_id)
            assert fetched.title == "SQL Server CRUD Test"
            print("READ: PASS")

            listed = documents.list_documents(limit=100, offset=0)
            assert any(d.document_id == document_id for d in listed)
            print("LIST: PASS")

            updated = documents.update_document(
                document_id,
                DocumentUpdate(
                    title="SQL Server CRUD Updated",
                    content="Updated integration test content.",
                ),
            )

            assert updated.title == "SQL Server CRUD Updated"
            print("UPDATE: PASS")

            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT operation
                        FROM dbo.document_audit
                        WHERE document_id = ?
                        ORDER BY audit_id
                        """,
                        (document_id,),
                    )
                    operations = [row[0] for row in cur.fetchall()]

            assert "INSERT" in operations, operations
            assert "UPDATE" in operations, operations
            print("AUDIT INSERT/UPDATE: PASS")

            result = documents.delete_document(document_id)
            assert result["deleted"] is True
            print("DELETE: PASS")

            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT COUNT(*)
                        FROM dbo.document_chunks
                        WHERE document_id = ?
                        """,
                        (document_id,),
                    )
                    assert cur.fetchone()[0] == 0

                    cur.execute(
                        """
                        SELECT operation
                        FROM dbo.document_audit
                        WHERE document_id = ?
                        ORDER BY audit_id
                        """,
                        (document_id,),
                    )
                    operations = [row[0] for row in cur.fetchall()]

            assert "DELETE" in operations, operations
            print("CASCADE DELETE: PASS")
            print("AUDIT DELETE: PASS")
            print("ALL DOCUMENT CRUD TESTS PASSED")

    finally:
        pool.close()


if __name__ == "__main__":
    main()
