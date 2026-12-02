from backend.api.services.sqlserver_hybrid import RankedDocument


def vector_search(
    cursor,
    *,
    vector: str,
    limit: int = 20,
) -> list[RankedDocument]:
    if not 1 <= limit <= 1000:
        raise ValueError("Limit must be between 1 and 1000.")

    cursor.execute(
        """
        WITH chunk_distances AS (
            SELECT
                c.document_id,
                c.content,
                c.chunk_id,
                VECTOR_DISTANCE(
                    'cosine',
                    c.embedding,
                    CAST(
                    CAST(? AS VARCHAR(MAX))
                    AS VECTOR(384)
                )
                ) AS distance
            FROM dbo.document_chunks AS c
            WHERE c.embedding IS NOT NULL
        ),
        ranked_chunks AS (
            SELECT
                document_id,
                content,
                distance,
                ROW_NUMBER() OVER (
                    PARTITION BY document_id
                    ORDER BY
                        distance ASC,
                        chunk_id ASC
                ) AS document_row
            FROM chunk_distances
        )
        SELECT TOP (?)
            document_id,
            content,
            distance
        FROM ranked_chunks
        WHERE document_row = 1
        ORDER BY
            distance ASC,
            document_id ASC
        """,
        (vector, limit),
    )

    rows = cursor.fetchall()

    return [
        RankedDocument(
            document_id=int(row[0]),
            content=str(row[1]),
            rank=index,
            score=float(row[2]),
        )
        for index, row in enumerate(rows, start=1)
    ]
