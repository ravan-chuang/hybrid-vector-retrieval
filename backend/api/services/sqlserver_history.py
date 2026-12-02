import logging

from backend.api import runtime

logger = logging.getLogger(__name__)

VALID_SEARCH_TYPES = frozenset({
    "keyword",
    "vector",
    "hybrid",
    "rerank",
})


def record_search(
    *,
    query: str,
    search_type: str,
    result_count: int,
    latency_ms: float,
) -> bool:
    """
    Best-effort search history recording.

    Search history failures must not cause an otherwise
    successful retrieval request to fail.
    """
    if search_type not in VALID_SEARCH_TYPES:
        raise ValueError(
            f"Unsupported search_type: {search_type}"
        )

    pool = runtime.get_db_pool()

    if pool is None:
        logger.warning(
            "Search history skipped: connection pool unavailable"
        )
        return False

    try:
        with pool.connection() as conn:
            cursor = conn.cursor()

            cursor.execute(
                """
                INSERT INTO dbo.search_history (
                    query_text,
                    search_type,
                    result_count,
                    latency_ms
                )
                VALUES (
                    CAST(? AS NVARCHAR(MAX)),
                    ?,
                    ?,
                    ?
                )
                """,
                (
                    query,
                    search_type,
                    result_count,
                    latency_ms,
                ),
            )

        return True

    except Exception:
        logger.exception(
            "Failed to record search history: %s",
            search_type,
        )
        return False
