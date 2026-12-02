import logging

from fastapi import APIRouter, HTTPException

from backend.api import runtime
from backend.api.schemas.tags import TagCreate, TagResponse


router = APIRouter()
logger = logging.getLogger(__name__)


def _get_pool():
    pool = runtime.get_db_pool()

    if pool is None:
        raise HTTPException(
            status_code=503,
            detail="Database connection pool is not ready.",
        )

    return pool


@router.post(
    "/documents/{document_id}/tags",
    response_model=TagResponse,
    tags=["Tags"],
)
def add_document_tag(
    document_id: int,
    request: TagCreate,
):
    pool = _get_pool()
    tag_name = request.name.strip()

    if not tag_name:
        raise HTTPException(
            status_code=422,
            detail="Tag name cannot be empty.",
        )

    try:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                # Lock the document to prevent concurrent deletion
                # while creating its tag association.
                cur.execute(
                    """
                    SELECT document_id
                    FROM dbo.documents WITH (UPDLOCK, HOLDLOCK)
                    WHERE document_id = ?
                    """,
                    (document_id,),
                )

                if cur.fetchone() is None:
                    raise HTTPException(
                        status_code=404,
                        detail="Document not found.",
                    )

                # Lock the matching key or key range.
                # The UNIQUE constraint on tags.name supports this.
                cur.execute(
                    """
                    SELECT tag_id, name
                    FROM dbo.tags WITH (UPDLOCK, HOLDLOCK)
                    WHERE name = ?
                    """,
                    (tag_name,),
                )

                row = cur.fetchone()

                if row is None:
                    cur.execute(
                        """
                        INSERT INTO dbo.tags (name)
                        OUTPUT INSERTED.tag_id, INSERTED.name
                        VALUES (?)
                        """,
                        (tag_name,),
                    )

                    tag_id, name = cur.fetchone()

                else:
                    tag_id, name = row

                # Avoid duplicate document-tag associations.
                cur.execute(
                    """
                    IF NOT EXISTS (
                        SELECT 1
                        FROM dbo.document_tags WITH (UPDLOCK, HOLDLOCK)
                        WHERE document_id = ?
                          AND tag_id = ?
                    )
                    BEGIN
                        INSERT INTO dbo.document_tags (
                            document_id,
                            tag_id
                        )
                        VALUES (?, ?)
                    END
                    """,
                    (
                        document_id,
                        tag_id,
                        document_id,
                        tag_id,
                    ),
                )

        return TagResponse(
            tag_id=tag_id,
            name=name,
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Failed to add document tag")
        raise HTTPException(
            status_code=500,
            detail="Failed to add document tag.",
        )


@router.get(
    "/documents/{document_id}/tags",
    response_model=list[TagResponse],
    tags=["Tags"],
)
def list_document_tags(document_id: int):
    pool = _get_pool()

    try:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT 1
                    FROM dbo.documents
                    WHERE document_id = ?
                    """,
                    (document_id,),
                )

                if cur.fetchone() is None:
                    raise HTTPException(
                        status_code=404,
                        detail="Document not found.",
                    )

                cur.execute(
                    """
                    SELECT
                        t.tag_id,
                        t.name
                    FROM dbo.tags AS t
                    INNER JOIN dbo.document_tags AS dt
                        ON dt.tag_id = t.tag_id
                    WHERE dt.document_id = ?
                    ORDER BY t.name
                    """,
                    (document_id,),
                )

                rows = cur.fetchall()

        return [
            TagResponse(tag_id=row[0], name=row[1])
            for row in rows
        ]

    except HTTPException:
        raise

    except Exception:
        logger.exception("Failed to list document tags")
        raise HTTPException(
            status_code=500,
            detail="Failed to load document tags.",
        )


@router.delete(
    "/documents/{document_id}/tags/{tag_id}",
    tags=["Tags"],
)
def remove_document_tag(
    document_id: int,
    tag_id: int,
):
    pool = _get_pool()

    try:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM dbo.document_tags
                    WHERE document_id = ?
                      AND tag_id = ?
                    """,
                    (document_id, tag_id),
                )

                deleted = cur.rowcount

                if deleted == 0:
                    raise HTTPException(
                        status_code=404,
                        detail="Document-tag association not found.",
                    )

        return {
            "document_id": document_id,
            "tag_id": tag_id,
            "deleted": True,
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Failed to remove document tag")
        raise HTTPException(
            status_code=500,
            detail="Failed to remove document tag.",
        )
