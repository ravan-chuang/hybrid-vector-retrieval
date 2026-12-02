from uuid import uuid4
from unittest.mock import patch

from fastapi import HTTPException

from backend.api.database import create_connection_pool
from backend.api.routers import tags
from backend.api.schemas.tags import TagCreate


def main():
    pool = create_connection_pool()

    document_id = None
    tag_id = None

    try:
        # Create a temporary document.
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SET NOCOUNT ON;

                    INSERT INTO dbo.documents (title)
                    VALUES (?);

                    SELECT CAST(SCOPE_IDENTITY() AS BIGINT);
                    """,
                    ("SQL Server Tags Integration Test",),
                )

                document_id = int(cur.fetchone()[0])

        with patch.object(
            tags.runtime,
            "get_db_pool",
            return_value=pool,
        ):
            tag_name = "test-" + uuid4().hex[:12]

            created = tags.add_document_tag(
                document_id,
                TagCreate(name=tag_name),
            )

            tag_id = created.tag_id
            print("CREATE TAG: PASS")

            repeated = tags.add_document_tag(
                document_id,
                TagCreate(name=tag_name),
            )

            assert repeated.tag_id == tag_id
            print("DUPLICATE TAG: PASS")

            listed = tags.list_document_tags(document_id)

            assert len([
                tag for tag in listed
                if tag.tag_id == tag_id
            ]) == 1

            print("LIST TAGS: PASS")

            removed = tags.remove_document_tag(
                document_id,
                tag_id,
            )

            assert removed["deleted"] is True
            print("REMOVE TAG: PASS")

            try:
                tags.remove_document_tag(
                    document_id,
                    tag_id,
                )
            except HTTPException as exc:
                assert exc.status_code == 404
                print("MISSING ASSOCIATION 404: PASS")
            else:
                raise AssertionError(
                    "Expected HTTPException(404)"
                )

        print("ALL TAG TESTS PASSED")

    finally:
        if document_id is not None:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        DELETE FROM dbo.documents
                        WHERE document_id = ?
                        """,
                        (document_id,),
                    )

        # Remove only the unique test tag.
        if tag_id is not None:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        DELETE FROM dbo.tags
                        WHERE tag_id = ?
                        """,
                        (tag_id,),
                    )

        pool.close()


if __name__ == "__main__":
    main()
