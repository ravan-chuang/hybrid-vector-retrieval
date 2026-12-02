import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/fiqa_sqlserver/full/test_runs.jsonl"
CONFIG = ROOT / "results/fiqa_sqlserver/full/selected_config.json"
QRELS = ROOT / "data/fiqa/fiqa/qrels/test.tsv"
OUTPUT = ROOT / "results/fiqa_sqlserver/full/error_analysis.json"

EPS = 1e-12


def load_qrels():
    qrels = {}

    with QRELS.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid = str(row["query-id"])
            docid = str(row["corpus-id"])
            score = int(row["score"])

            if score > 0:
                qrels.setdefault(qid, {})[docid] = score

    return qrels


def ndcg10(ranked, relevant):
    gains = [
        relevant.get(docid, 0)
        for docid in ranked[:10]
    ]

    dcg = sum(
        (2 ** gain - 1) / math.log2(rank + 1)
        for rank, gain in enumerate(gains, start=1)
    )

    ideal = sorted(relevant.values(), reverse=True)[:10]

    idcg = sum(
        (2 ** gain - 1) / math.log2(rank + 1)
        for rank, gain in enumerate(ideal, start=1)
    )

    return dcg / idcg if idcg else 0.0


def rrf(lexical, dense, weight, k):
    scores = {}

    for rank, item in enumerate(lexical, start=1):
        docid = str(item[0])
        scores[docid] = scores.get(docid, 0.0) + (
            weight / (k + rank)
        )

    for rank, item in enumerate(dense, start=1):
        docid = str(item[0])
        scores[docid] = scores.get(docid, 0.0) + (
            (1 - weight) / (k + rank)
        )

    return [
        docid
        for docid, _ in sorted(
            scores.items(),
            key=lambda x: (-x[1], x[0]),
        )
    ]


def ranks(results):
    return {
        str(item[0]): rank
        for rank, item in enumerate(results, start=1)
    }


def analyze():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))

    weight = float(config["lexical_weight"])
    k = int(config["rrf_k"])

    qrels = load_qrels()

    records = []
    counts = Counter()

    with RUNS.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            item = json.loads(line)

            qid = str(item["query_id"])
            relevant = qrels[qid]

            lexical = item["freetext"]["results"]
            dense = item["dense"]["results"]

            dense_ids = [str(x[0]) for x in dense]
            lexical_ids = [str(x[0]) for x in lexical]

            hybrid_ids = rrf(lexical, dense, weight, k)

            dense_score = ndcg10(dense_ids, relevant)
            hybrid_score = ndcg10(hybrid_ids, relevant)

            delta = hybrid_score - dense_score

            if delta > EPS:
                outcome = "win"
            elif delta < -EPS:
                outcome = "loss"
            else:
                outcome = "tie"

            counts[outcome] += 1

            dense_ranks = ranks(dense)
            lexical_ranks = ranks(lexical)

            hybrid_ranks = {
                docid: rank
                for rank, docid in enumerate(hybrid_ids, start=1)
            }

            relevant_ids = set(relevant)

            lexical_only_relevant = (
                relevant_ids
                & set(lexical_ids)
                - set(dense_ids)
            )

            dense_only_relevant = (
                relevant_ids
                & set(dense_ids)
                - set(lexical_ids)
            )

            common_relevant = (
                relevant_ids
                & set(dense_ids)
                & set(lexical_ids)
            )

            counts["lexical_only_relevant_total"] += len(
                lexical_only_relevant
            )

            if lexical_only_relevant:
                counts["queries_with_lexical_only_relevant"] += 1

            if any(
                hybrid_ranks.get(docid, float("inf")) <= 10
                for docid in lexical_only_relevant
            ):
                counts["queries_lexical_rescue_top10"] += 1

            detail = {
                "query_id": qid,
                "query": item["query"],
                "outcome": outcome,
                "dense_ndcg10": dense_score,
                "hybrid_ndcg10": hybrid_score,
                "delta_ndcg10": delta,
                "relevant_count": len(relevant_ids),
                "lexical_only_relevant": sorted(
                    lexical_only_relevant
                ),
                "dense_only_relevant": sorted(
                    dense_only_relevant
                ),
                "common_relevant": sorted(
                    common_relevant
                ),
                "relevant_ranks": {
                    docid: {
                        "dense": dense_ranks.get(docid),
                        "freetext": lexical_ranks.get(docid),
                        "hybrid": hybrid_ranks.get(docid),
                    }
                    for docid in sorted(relevant_ids)
                },
                "dense_top10": dense_ids[:10],
                "hybrid_top10": hybrid_ids[:10],
            }

            records.append(detail)

    if len(records) != 648:
        raise RuntimeError(
            f"Expected 648 TEST queries, got {len(records)}"
        )

    wins = sorted(
        (r for r in records if r["outcome"] == "win"),
        key=lambda x: -x["delta_ndcg10"],
    )

    losses = sorted(
        (r for r in records if r["outcome"] == "loss"),
        key=lambda x: x["delta_ndcg10"],
    )

    result = {
        "configuration": {
            "lexical_weight": weight,
            "dense_weight": 1 - weight,
            "rrf_k": k,
            "queries": len(records),
        },
        "counts": dict(counts),
        "top10_wins": wins[:10],
        "top10_losses": losses[:10],
        "queries": records,
    }

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {OUTPUT}"
        )

    OUTPUT.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=== FIQA QUERY-LEVEL ERROR ANALYSIS ===")
    print("Queries:", len(records))
    print("Hybrid wins:", counts["win"])
    print("Ties:", counts["tie"])
    print("Dense wins:", counts["loss"])

    print(
        "Lexical-only relevant documents:",
        counts["lexical_only_relevant_total"],
    )

    print(
        "Queries with lexical-only relevant:",
        counts["queries_with_lexical_only_relevant"],
    )

    print(
        "Queries with lexical-only relevant in Hybrid Top10:",
        counts["queries_lexical_rescue_top10"],
    )

    print("\n=== TOP 5 HYBRID WINS ===")

    for row in wins[:5]:
        print(
            f"QID={row['query_id']} "
            f"delta={row['delta_ndcg10']:+.4f} "
            f"query={row['query'][:90]}"
        )

    print("\n=== TOP 5 HYBRID LOSSES ===")

    for row in losses[:5]:
        print(
            f"QID={row['query_id']} "
            f"delta={row['delta_ndcg10']:+.4f} "
            f"query={row['query'][:90]}"
        )

    print("\nOutput:", OUTPUT)
    print("FIQA ERROR ANALYSIS: PASS")


if __name__ == "__main__":
    analyze()
