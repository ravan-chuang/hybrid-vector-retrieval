import time

from fastapi import APIRouter, HTTPException

from backend.api import runtime
from backend.api.schemas.search import (
    HybridSearchRequest,
    HybridSearchResponse,
    HybridSearchResult,
)
from backend.api.services.sqlserver_fts import fulltext_search
from backend.api.services.sqlserver_vector import vector_search
from backend.api.services.sqlserver_hybrid import weighted_rrf
from backend.api.services.sqlserver_history import record_search


router = APIRouter()


def vector_to_sqlserver(embedding):
    return "[" + ",".join(
        str(float(value))
        for value in embedding
    ) + "]"


@router.post(
    "/search/hybrid",
    response_model=HybridSearchResponse,
    tags=["SQL Server Search"],
)
def hybrid_search(request: HybridSearchRequest):
    if request.corpus != "application":
        raise HTTPException(
            status_code=422,
            detail="SQL Server currently supports application corpus only.",
        )

    if request.lexical_backend != "postgresql_fts":
        raise HTTPException(
            status_code=422,
            detail="SQL Server currently supports native FTS only.",
        )

    model = runtime.get_model()
    pool = runtime.get_db_pool()

    if model is None or pool is None:
        raise HTTPException(
            status_code=503,
            detail="Search service is not ready.",
        )

    total_start = time.perf_counter()

    embedding_start = time.perf_counter()

    embedding = model.encode(
        request.query,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    vector = vector_to_sqlserver(embedding)

    embedding_ms = (
        time.perf_counter() - embedding_start
    ) * 1000

    try:
        pool_start = time.perf_counter()

        with pool.connection() as conn:
            pool_wait_ms = (
                time.perf_counter() - pool_start
            ) * 1000

            cursor = conn.cursor()

            lexical_start = time.perf_counter()

            lexical_results = fulltext_search(
                cursor,
                query=request.query,
                limit=request.candidate_k,
            )

            lexical_ms = (
                time.perf_counter() - lexical_start
            ) * 1000

            vector_start = time.perf_counter()

            vector_results = vector_search(
                cursor,
                vector=vector,
                limit=request.candidate_k,
            )

            vector_ms = (
                time.perf_counter() - vector_start
            ) * 1000

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"SQL Server retrieval failed: {exc}",
        ) from exc

    fusion_start = time.perf_counter()

    ranked = weighted_rrf(
        lexical_results,
        vector_results,
        lexical_weight=request.lexical_weight,
        vector_weight=request.dense_weight,
        rrf_k=request.rrf_k,
        limit=request.top_k,
    )

    fusion_ms = (
        time.perf_counter() - fusion_start
    ) * 1000

    results = [
        HybridSearchResult(
            document_id=row["document_id"],
            external_id=str(row["document_id"]),
            content=row["content"],
            rrf_score=row["rrf_score"],
            lexical_rank=row["lexical_rank"],
            vector_rank=row["vector_rank"],
        )
        for row in ranked
    ]

    total_ms = (
        time.perf_counter() - total_start
    ) * 1000

    record_search(
        query=request.query,
        search_type="hybrid",
        result_count=len(results),
        latency_ms=total_ms,
    )

    return HybridSearchResponse(
        query=request.query,
        method="sqlserver_fts_exact_vector_weighted_rrf",
        top_k=request.top_k,
        candidate_k=request.candidate_k,
        ef_search=0,
        effective_ef_search=0,
        rrf_k=request.rrf_k,
        lexical_weight=request.lexical_weight,
        dense_weight=request.dense_weight,
        embedding_ms=round(embedding_ms, 3),
        lexical_ms=round(lexical_ms, 3),
        vector_ms=round(vector_ms, 3),
        fusion_ms=round(fusion_ms, 3),
        total_ms=round(total_ms, 3),
        pool_wait_ms=round(pool_wait_ms, 3),
        bm25_search_ms=0.0,
        metadata_fetch_ms=0.0,
        results=results,
    )


# ============================================================
# SQL Server standalone search endpoints
# ============================================================

from backend.api.schemas.sqlserver_search import (
    SQLServerSearchRequest,
    SQLServerLexicalResult,
    SQLServerLexicalResponse,
    SQLServerVectorResult,
    SQLServerVectorResponse,
)


@router.post(
    "/search/lexical",
    response_model=SQLServerLexicalResponse,
    tags=["SQL Server Search"],
)
def lexical_search(request: SQLServerSearchRequest):
    model = runtime.get_model()
    pool = runtime.get_db_pool()

    if pool is None:
        raise HTTPException(
            status_code=503,
            detail="SQL Server connection pool is not ready.",
        )

    total_start = time.perf_counter()

    try:
        retrieval_start = time.perf_counter()

        with pool.connection() as conn:
            cursor = conn.cursor()

            ranked = fulltext_search(
                cursor,
                query=request.query,
                limit=request.top_k,
            )

        retrieval_ms = (
            time.perf_counter() - retrieval_start
        ) * 1000

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="SQL Server lexical retrieval failed.",
        )

    results = [
        SQLServerLexicalResult(
            document_id=row.document_id,
            external_id=str(row.document_id),
            content=row.content,
            score=row.score,
            rank=row.rank,
        )
        for row in ranked
    ]

    total_ms = (
        time.perf_counter() - total_start
    ) * 1000

    record_search(
        query=request.query,
        search_type="keyword",
        result_count=len(results),
        latency_ms=total_ms,
    )

    return SQLServerLexicalResponse(
        query=request.query,
        method="sqlserver_native_fts",
        top_k=request.top_k,
        retrieval_ms=round(retrieval_ms, 3),
        total_ms=round(
            (time.perf_counter() - total_start) * 1000,
            3,
        ),
        results=results,
    )


@router.post(
    "/search/vector",
    response_model=SQLServerVectorResponse,
    tags=["SQL Server Search"],
)
def standalone_vector_search(request: SQLServerSearchRequest):
    model = runtime.get_model()
    pool = runtime.get_db_pool()

    if model is None or pool is None:
        raise HTTPException(
            status_code=503,
            detail="Search service is not ready.",
        )

    total_start = time.perf_counter()

    embedding_start = time.perf_counter()

    embedding = model.encode(
        request.query,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    vector = vector_to_sqlserver(embedding)

    embedding_ms = (
        time.perf_counter() - embedding_start
    ) * 1000

    try:
        retrieval_start = time.perf_counter()

        with pool.connection() as conn:
            cursor = conn.cursor()

            ranked = vector_search(
                cursor,
                vector=vector,
                limit=request.top_k,
            )

        retrieval_ms = (
            time.perf_counter() - retrieval_start
        ) * 1000

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="SQL Server vector retrieval failed.",
        )

    results = [
        SQLServerVectorResult(
            document_id=row.document_id,
            external_id=str(row.document_id),
            content=row.content,
            distance=row.score,
            similarity=1.0 - row.score,
            rank=row.rank,
        )
        for row in ranked
    ]

    total_ms = (
        time.perf_counter() - total_start
    ) * 1000

    record_search(
        query=request.query,
        search_type="vector",
        result_count=len(results),
        latency_ms=total_ms,
    )

    return SQLServerVectorResponse(
        query=request.query,
        method="sqlserver_exact_cosine",
        top_k=request.top_k,
        embedding_ms=round(embedding_ms, 3),
        retrieval_ms=round(retrieval_ms, 3),
        total_ms=round(
            (time.perf_counter() - total_start) * 1000,
            3,
        ),
        results=results,
    )
