from fastapi import APIRouter, HTTPException, Query

from backend.api import runtime


router = APIRouter(
    prefix="/statistics",
    tags=["SQL Server Statistics"],
)


def get_pool():
    pool = runtime.get_db_pool()

    if pool is None:
        raise HTTPException(
            status_code=503,
            detail="Database connection pool is not ready.",
        )

    return pool


@router.get("/overview")
def get_overview():
    pool = get_pool()

    with pool.connection() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) AS document_count,
                COALESCE(SUM(chunk_count), 0) AS chunk_count
            FROM dbo.v_document_summary
        """)

        row = cursor.fetchone()

        document_count = int(row[0])
        chunk_count = int(row[1])

        cursor.execute("""
            SELECT
                search_type,
                total_searches,
                avg_latency_ms,
                total_results
            FROM dbo.v_search_statistics
            ORDER BY search_type
        """)

        statistics = []

        for row in cursor.fetchall():
            statistics.append({
                "search_type": row[0],
                "total_searches": int(row[1]),
                "avg_latency_ms": (
                    float(row[2])
                    if row[2] is not None
                    else None
                ),
                "total_results": int(row[3]),
            })

    return {
        "database": "SQL Server 2025",
        "document_count": document_count,
        "chunk_count": chunk_count,
        "total_searches": sum(
            item["total_searches"]
            for item in statistics
        ),
        "search_statistics": statistics,
    }


@router.get("/history")
def get_history(
    limit: int = Query(default=20, ge=1, le=100),
):
    pool = get_pool()

    with pool.connection() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT TOP (?)
                search_id,
                query_text,
                search_type,
                result_count,
                latency_ms,
                created_at
            FROM dbo.search_history
            ORDER BY search_id DESC
        """, (limit,))

        rows = cursor.fetchall()

    return [
        {
            "search_id": int(row[0]),
            "query": row[1],
            "search_type": row[2],
            "result_count": row[3],
            "latency_ms": (
                float(row[4])
                if row[4] is not None
                else None
            ),
            "created_at": row[5].isoformat(),
        }
        for row in rows
    ]


@router.get("/audit")
def get_audit(
    limit: int = Query(default=20, ge=1, le=100),
):
    pool = get_pool()

    with pool.connection() as conn:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT TOP (?)
                audit_id,
                document_id,
                operation,
                old_title,
                new_title,
                changed_at
            FROM dbo.document_audit
            ORDER BY audit_id DESC
        """, (limit,))

        rows = cursor.fetchall()

    return [
        {
            "audit_id": int(row[0]),
            "document_id": int(row[1]),
            "operation": row[2],
            "old_title": row[3],
            "new_title": row[4],
            "changed_at": row[5].isoformat(),
        }
        for row in rows
    ]
