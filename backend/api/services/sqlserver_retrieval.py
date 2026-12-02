def application_vector_search(
    cur,
    *,
    vector: str,
    limit: int,
):
    """
    Exact cosine vector search over application document chunks.

    Returns:
        (document_id, external_id, content, distance)
    """

    cur.execute(
        """
        SELECT TOP (?)
            d.document_id,
            CAST(d.document_id AS NVARCHAR(50)) AS external_id,
            c.content,
            VECTOR_DISTANCE(
                'cosine',
                c.embedding,
                CAST(? AS VECTOR(384))
            ) AS distance
        FROM dbo.document_chunks AS c
        INNER JOIN dbo.documents AS d
            ON d.document_id = c.document_id
        WHERE c.embedding IS NOT NULL
        ORDER BY
            distance ASC,
            d.document_id ASC
        """,
        (limit, vector),
    )

    return cur.fetchall()
