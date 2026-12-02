from dataclasses import dataclass


@dataclass(frozen=True)
class RankedDocument:
    document_id: int
    content: str
    rank: int
    score: float


def weighted_rrf(
    lexical_results: list[RankedDocument],
    vector_results: list[RankedDocument],
    lexical_weight: float = 0.4,
    vector_weight: float = 0.6,
    rrf_k: int = 60,
    limit: int = 10,
) -> list[dict]:
    if lexical_weight < 0 or vector_weight < 0:
        raise ValueError("Weights must be non-negative.")

    if lexical_weight + vector_weight <= 0:
        raise ValueError("At least one weight must be positive.")

    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative.")

    if limit < 1:
        raise ValueError("limit must be positive.")

    total_weight = lexical_weight + vector_weight

    lexical_weight /= total_weight
    vector_weight /= total_weight

    merged = {}

    for results, weight, source in (
        (lexical_results, lexical_weight, "lexical"),
        (vector_results, vector_weight, "vector"),
    ):
        seen = set()

        for item in results:
            if item.rank < 1:
                raise ValueError("Rank must start at 1.")

            if item.document_id in seen:
                continue

            seen.add(item.document_id)

            document = merged.setdefault(
                item.document_id,
                {
                    "document_id": item.document_id,
                    "content": item.content,
                    "rrf_score": 0.0,
                    "lexical_rank": None,
                    "vector_rank": None,
                    "lexical_score": None,
                    "vector_score": None,
                },
            )

            document["rrf_score"] += (
                weight / (rrf_k + item.rank)
            )

            document[f"{source}_rank"] = item.rank
            document[f"{source}_score"] = item.score

    return sorted(
        merged.values(),
        key=lambda row: (
            -row["rrf_score"],
            row["document_id"],
        ),
    )[:limit]
