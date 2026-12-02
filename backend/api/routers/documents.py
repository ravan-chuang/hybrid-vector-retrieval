from fastapi import APIRouter, HTTPException

from backend.api import runtime
from backend.api.schemas.documents import (
    DocumentCreate,
    DocumentUpdate,
    DocumentResponse,
)
from backend.api.services.embedding import vector_to_pg


router = APIRouter()


def _get_pool():
    pool = runtime.get_db_pool()
    if pool is None:
        raise HTTPException(
            status_code=503,
            detail="Database connection pool is not ready.",
        )
    return pool


def _encode_content(content: str) -> str:
    model = runtime.get_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Embedding model is not ready.",
        )

    embedding = model.encode(
        content,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vector_to_pg(embedding)


def _response(row):
    return DocumentResponse(
        document_id=row[0],
        title=row[1],
        content=row[2] or "",
        author=row[3],
        source=row[4],
        publication_year=row[5],
        created_at=row[6].isoformat(),
    )


_DOCUMENT_SELECT = """
SELECT
    d.document_id,
    d.title,
    c.content,
    d.author,
    d.source,
    d.publication_year,
    d.created_at
FROM dbo.documents AS d
LEFT JOIN dbo.document_chunks AS c
    ON c.document_id = d.document_id
   AND c.chunk_index = 0
"""


@router.post(
    "/documents",
    response_model=DocumentResponse,
    status_code=201,
    tags=["Documents"],
)
def create_document(request: DocumentCreate):
    pool = _get_pool()
    vector = _encode_content(request.content)

    with pool.connection() as conn:
        with conn.cursor() as cur:
            # OUTPUT INSERTED returns the generated identity and timestamp.
            cur.execute(
                """
                SET NOCOUNT ON;

                INSERT INTO dbo.documents (
                    title,
                    author,
                    source,
                    publication_year
                )
                VALUES (?, ?, ?, ?);

                SELECT document_id, created_at
                FROM dbo.documents
                WHERE document_id = CAST(SCOPE_IDENTITY() AS BIGINT);
                """,
                (
                    request.title,
                    request.author,
                    request.source,
                    request.publication_year,
                ),
            )

            document_id, created_at = cur.fetchone()

            cur.execute(
                """
                INSERT INTO dbo.document_chunks (
                    document_id,
                    chunk_index,
                    content,
                    embedding
                )
                VALUES (?, 0, ?, CAST(CAST(? AS VARCHAR(MAX)) AS VECTOR(384)))
                """,
                (document_id, request.content, vector),
            )

    return DocumentResponse(
        document_id=document_id,
        title=request.title,
        content=request.content,
        author=request.author,
        source=request.source,
        publication_year=request.publication_year,
        created_at=created_at.isoformat(),
    )


@router.get(
    "/documents",
    response_model=list[DocumentResponse],
    tags=["Documents"],
)
def list_documents(limit: int = 20, offset: int = 0):
    pool = _get_pool()

    limit = max(1, min(limit, 100))
    offset = max(0, offset)

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                _DOCUMENT_SELECT
                + """
                ORDER BY d.document_id DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
                """,
                (offset, limit),
            )
            rows = cur.fetchall()

    return [_response(row) for row in rows]


@router.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    tags=["Documents"],
)
def get_document(document_id: int):
    pool = _get_pool()

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                _DOCUMENT_SELECT
                + """
                WHERE d.document_id = ?
                """,
                (document_id,),
            )
            row = cur.fetchone()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return _response(row)


@router.put(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    tags=["Documents"],
)
def update_document(document_id: int, request: DocumentUpdate):
    pool = _get_pool()

    # Generate embeddings before opening a database transaction.
    vector = None
    if request.content is not None:
        vector = _encode_content(request.content)

    with pool.connection() as conn:
        with conn.cursor() as cur:
            # UPDLOCK serializes concurrent updates to this document.
            cur.execute(
                """
                SELECT
                    title,
                    author,
                    source,
                    publication_year,
                    created_at
                FROM dbo.documents WITH (UPDLOCK, ROWLOCK)
                WHERE document_id = ?
                """,
                (document_id,),
            )

            row = cur.fetchone()

            if row is None:
                raise HTTPException(
                    status_code=404,
                    detail="Document not found.",
                )

            title, author, source, year, created_at = row

            if request.title is not None:
                title = request.title

            fields = request.model_fields_set

            if "author" in fields:
                author = request.author

            if "source" in fields:
                source = request.source

            if "publication_year" in fields:
                year = request.publication_year

            cur.execute(
                """
                UPDATE dbo.documents
                SET
                    title = ?,
                    author = ?,
                    source = ?,
                    publication_year = ?
                WHERE document_id = ?
                """,
                (title, author, source, year, document_id),
            )

            if request.content is not None:
                cur.execute(
                    """
                    UPDATE dbo.document_chunks
                    SET
                        content = ?,
                        embedding = CAST(CAST(? AS VARCHAR(MAX)) AS VECTOR(384))
                    WHERE document_id = ?
                      AND chunk_index = 0
                    """,
                    (request.content, vector, document_id),
                )

                if cur.rowcount == 0:
                    cur.execute(
                        """
                        INSERT INTO dbo.document_chunks (
                            document_id,
                            chunk_index,
                            content,
                            embedding
                        )
                        VALUES (?, 0, ?, CAST(CAST(? AS VARCHAR(MAX)) AS VECTOR(384)))
                        """,
                        (document_id, request.content, vector),
                    )

                content = request.content

            else:
                cur.execute(
                    """
                    SELECT content
                    FROM dbo.document_chunks
                    WHERE document_id = ?
                      AND chunk_index = 0
                    """,
                    (document_id,),
                )

                chunk = cur.fetchone()
                content = chunk[0] if chunk else ""

    return DocumentResponse(
        document_id=document_id,
        title=title,
        content=content or "",
        author=author,
        source=source,
        publication_year=year,
        created_at=created_at.isoformat(),
    )


@router.delete(
    "/documents/{document_id}",
    tags=["Documents"],
)
def delete_document(document_id: int):
    pool = _get_pool()

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM dbo.documents
                WHERE document_id = ?
                """,
                (document_id,),
            )

            deleted = cur.rowcount

    if deleted == 0:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return {
        "deleted": True,
        "document_id": document_id,
    }
