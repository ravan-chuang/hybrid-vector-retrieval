import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8001"

TESTS = [
    (
        "Lexical",
        "/search/lexical",
        {"query": "hybrid retrieval", "top_k": 10},
    ),
    (
        "Vector",
        "/search/vector",
        {"query": "semantic document search", "top_k": 10},
    ),
    (
        "Hybrid",
        "/search/hybrid",
        {
            "query": "vector search",
            "corpus": "application",
            "top_k": 10,
            "candidate_k": 30,
            "rrf_k": 60,
            "lexical_weight": 0.5,
            "dense_weight": 0.5,
        },
    ),
]


def post(path, payload):
    request = Request(
        BASE_URL + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=30) as response:
            assert response.status == 200
            return json.load(response)
    except HTTPError as exc:
        print(f"HTTP ERROR {exc.code}: {exc.read().decode()}")
        raise
    except URLError as exc:
        print(f"CONNECTION ERROR: {exc}")
        raise


def main():
    for name, path, payload in TESTS:
        data = post(path, payload)
        results = data["results"]

        assert results, f"{name}: no results returned"

        document_ids = [row["document_id"] for row in results]

        assert len(document_ids) == len(set(document_ids)), (
            f"{name}: duplicate documents"
        )

        assert len(results) <= payload["top_k"]

        print(f"\n{'=' * 65}")
        print(f"{name.upper()} SEARCH")
        print(f"{'=' * 65}")
        print(f"Method: {data['method']}")
        print(f"Query: {data['query']}")
        print(f"Results: {len(results)}")
        print(f"Total latency: {data['total_ms']:.3f} ms")

        for index, row in enumerate(results[:5], start=1):
            print(f"\n#{index} | Document {row['document_id']}")

            if name == "Lexical":
                assert math.isfinite(row["score"])
                print(f"FTS score: {row['score']:.4f}")

            elif name == "Vector":
                assert math.isfinite(row["distance"])
                assert math.isclose(
                    row["similarity"],
                    1.0 - row["distance"],
                    abs_tol=1e-6,
                )
                print(f"Distance: {row['distance']:.4f}")
                print(f"Similarity: {row['similarity']:.4f}")

            else:
                lexical_rank = row["lexical_rank"]
                vector_rank = row["vector_rank"]

                expected_rrf = (
                    (0.5 / (60 + lexical_rank) if lexical_rank else 0)
                    +
                    (0.5 / (60 + vector_rank) if vector_rank else 0)
                )

                assert math.isclose(
                    row["rrf_score"],
                    expected_rrf,
                    abs_tol=1e-9,
                )

                print(f"RRF score: {row['rrf_score']:.8f}")
                print(f"Lexical rank: {lexical_rank}")
                print(f"Vector rank: {vector_rank}")

            print(f"Content: {row['content'][:160]}")

        print(f"\n{name.upper()} SEARCH: PASS")

    print("\nALL THREE SEARCH MODES: PASS")


if __name__ == "__main__":
    main()
