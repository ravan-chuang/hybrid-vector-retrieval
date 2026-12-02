from backend.api.services.sqlserver_hybrid import RankedDocument


def fulltext_search(
    cursor,
    *,
    query: str,
    limit: int = 20,
) -> list[RankedDocument]:
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not 1 <= limit <= 1000:
        raise ValueError("Limit must be between 1 and 1000.")

    # SQL Server CONTAINSTABLE 使用 Full-Text Search 語法。
    # 這裡將使用者輸入視為單一 phrase，並跳脫雙引號。
    phrase = '"' + query.strip().replace('"', '""') + '"'

    cursor.execute(
        """
        WITH chunk_matches AS (
            SELECT
                c.document_id,
                c.content,
                ft.[RANK] AS fts_rank,
                ROW_NUMBER() OVER (
                    PARTITION BY c.document_id
                    ORDER BY
                        ft.[RANK] DESC,
                        c.chunk_id ASC
                ) AS document_row
            FROM CONTAINSTABLE(
                dbo.document_chunks,
                content,
                ?
            ) AS ft
            INNER JOIN dbo.document_chunks AS c
                ON c.chunk_id = ft.[KEY]
        )
        SELECT TOP (?)
            document_id,
            content,
            fts_rank
        FROM chunk_matches
        WHERE document_row = 1
        ORDER BY
            fts_rank DESC,
            document_id ASC
        """,
        (phrase, limit),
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
