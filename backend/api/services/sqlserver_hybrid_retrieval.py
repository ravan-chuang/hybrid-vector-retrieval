from backend.api.services.sqlserver_fts import fulltext_search
from backend.api.services.sqlserver_vector import vector_search
from backend.api.services.sqlserver_hybrid import weighted_rrf


def hybrid_search(
    cursor,
    *,
    query: str,
    vector: str,
    limit: int = 10,
    candidate_limit: int = 50,
    lexical_weight: float = 0.4,
    vector_weight: float = 0.6,
):
    if candidate_limit < limit:
        raise ValueError(
            "candidate_limit must be >= limit."
        )

    lexical_results = fulltext_search(
        cursor,
        query=query,
        limit=candidate_limit,
    )

    vector_results = vector_search(
        cursor,
        vector=vector,
        limit=candidate_limit,
    )

    return weighted_rrf(
        lexical_results,
        vector_results,
        lexical_weight=lexical_weight,
        vector_weight=vector_weight,
        limit=limit,
    )
