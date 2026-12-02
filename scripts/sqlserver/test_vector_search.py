from backend.api.database import create_connection_pool
from backend.api.services.sqlserver_retrieval import (
    application_vector_search,
)


def make_vector(index: int) -> str:
    values = [0.0] * 384
    values[index] = 1.0
    return "[" + ",".join(map(str, values)) + "]"


def insert_document(cur, title: str, vector: str):
    cur.execute(
        """
        SET NOCOUNT ON;

        INSERT INTO dbo.documents (title)
        VALUES (?);

        SELECT CAST(SCOPE_IDENTITY() AS BIGINT);
        """,
        (title,),
    )

    document_id = int(cur.fetchone()[0])

    cur.execute(
        """
        INSERT INTO dbo.document_chunks (
            document_id,
            chunk_index,
            content,
            embedding
        )
        VALUES (?, 0, ?, CAST(? AS VECTOR(384)))
        """,
        (document_id, title, vector),
    )

    return document_id


def main():
    pool = create_connection_pool()

    try:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                vector_a = make_vector(0)
                vector_b = make_vector(1)

                id_a = insert_document(
                    cur,
                    "Vector Search Test A",
                    vector_a,
                )

                id_b = insert_document(
                    cur,
                    "Vector Search Test B",
                    vector_b,
                )

                rows = application_vector_search(
                    cur,
                    vector=vector_a,
                    limit=10,
                )

                result_ids = [int(row[0]) for row in rows]

                assert id_a in result_ids
                assert id_b in result_ids

                assert result_ids.index(id_a) < result_ids.index(id_b)

                distance_a = next(
                    float(row[3])
                    for row in rows
                    if row[0] == id_a
                )

                assert abs(distance_a) < 1e-5

                print("VECTOR DISTANCE: PASS")
                print("VECTOR RANKING: PASS")

                cur.execute(
                    """
                    DELETE FROM dbo.documents
                    WHERE document_id IN (?, ?)
                    """,
                    (id_a, id_b),
                )

                print("VECTOR CLEANUP: PASS")

        print("ALL VECTOR SEARCH TESTS PASSED")

    finally:
        pool.close()


if __name__ == "__main__":
    main()
