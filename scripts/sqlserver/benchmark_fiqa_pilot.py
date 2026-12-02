import csv
import json
import math
import os
import re
import statistics
import time
from pathlib import Path

import pyodbc
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
QUERY_FILE = ROOT / "results/fiqa_sqlserver/test_queries.json"
QRELS_FILE = ROOT / "data/fiqa/fiqa/qrels/test.tsv"
OUTPUT = ROOT / "results/fiqa_sqlserver/pilot_results.json"

DATABASE = "HybridRetrievalFiQA"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

PILOT_SIZE = 10
CANDIDATE_K = 100
EVAL_K = 10
RRF_K = 60

# SQL Server FTS does not implement BM25.
# This is a native SQL Server FTS baseline.

def connect():
    password = os.environ["MSSQL_PASSWORD"]

    return pyodbc.connect(
        "DRIVER={ODBC Driver 18 for SQL Server};"
        "SERVER=127.0.0.1,14334;"
        f"DATABASE={DATABASE};"
        "UID=sa;"
        f"PWD={{{password}}};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;",
        autocommit=True,
    )


def load_queries():
    return json.loads(QUERY_FILE.read_text(encoding="utf-8"))


def load_qrels():
    qrels = {}

    with QRELS_FILE.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid = str(row["query-id"])
            docid = str(row["corpus-id"])
            score = int(row["score"])
            qrels.setdefault(qid, {})[docid] = score

    return qrels


def normalize_docid(source):
    if not source.startswith("fiqa:"):
        raise ValueError(f"Unexpected source: {source}")

    return source.removeprefix("fiqa:")


def fts_expression(query):
    # Extract alphanumeric terms and avoid raw FTS syntax injection.
    terms = re.findall(r"[A-Za-z0-9]+", query.lower())

    # Deduplicate while preserving order.
    terms = list(dict.fromkeys(terms))

    if not terms:
        return None

    # OR gives broader lexical candidate coverage.
    return " OR ".join(f'"{term}"' for term in terms)


def search_fts(cursor, query):
    expression = fts_expression(query)

    if expression is None:
        return []

    sql = f"""
    SELECT TOP ({CANDIDATE_K})
        d.source,
        ft.[RANK]
    FROM CONTAINSTABLE(
        dbo.document_chunks,
        content,
        ?
    ) AS ft
    JOIN dbo.document_chunks AS c
        ON c.chunk_id = ft.[KEY]
    JOIN dbo.documents AS d
        ON d.document_id = c.document_id
    ORDER BY
        ft.[RANK] DESC,
        d.source ASC
    """

    cursor.execute(sql, expression)

    return [
        (normalize_docid(row[0]), float(row[1]))
        for row in cursor.fetchall()
    ]


def search_dense(cursor, vector_json):
    sql = f"""
    SELECT TOP ({CANDIDATE_K})
        d.source,
        VECTOR_DISTANCE(
            'cosine',
            c.embedding,
            CAST(CAST(? AS VARCHAR(MAX)) AS VECTOR(384))
        ) AS distance
    FROM dbo.document_chunks AS c
    JOIN dbo.documents AS d
        ON d.document_id = c.document_id
    WHERE c.embedding IS NOT NULL
    ORDER BY
        distance ASC,
        d.source ASC
    """

    cursor.execute(sql, vector_json)

    return [
        (normalize_docid(row[0]), float(row[1]))
        for row in cursor.fetchall()
    ]


def weighted_rrf(fts, dense):
    scores = {}

    for rank, (docid, _) in enumerate(fts, start=1):
        scores[docid] = scores.get(docid, 0.0) + (
            0.5 / (RRF_K + rank)
        )

    for rank, (docid, _) in enumerate(dense, start=1):
        scores[docid] = scores.get(docid, 0.0) + (
            0.5 / (RRF_K + rank)
        )

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0]),
    )


def metrics(ranked_docids, relevant):
    ranked_docids = ranked_docids[:EVAL_K]

    gains = [
        relevant.get(docid, 0)
        for docid in ranked_docids
    ]

    dcg = sum(
        (2 ** gain - 1) / math.log2(rank + 1)
        for rank, gain in enumerate(gains, start=1)
    )

    ideal_gains = sorted(
        relevant.values(),
        reverse=True,
    )[:EVAL_K]

    idcg = sum(
        (2 ** gain - 1) / math.log2(rank + 1)
        for rank, gain in enumerate(ideal_gains, start=1)
    )

    ndcg = dcg / idcg if idcg else 0.0

    relevant_ids = {
        docid
        for docid, score in relevant.items()
        if score > 0
    }

    hits = [
        rank
        for rank, docid in enumerate(ranked_docids, start=1)
        if docid in relevant_ids
    ]

    recall = (
        len(hits) / len(relevant_ids)
        if relevant_ids else 0.0
    )

    mrr = 1.0 / hits[0] if hits else 0.0

    return {
        "nDCG@10": ndcg,
        "Recall@10": recall,
        "MRR@10": mrr,
    }


def summarize(records):
    summary = {}

    for method in ["fts", "dense", "hybrid"]:
        method_records = [
            record[method]
            for record in records
        ]

        summary[method] = {
            metric: statistics.mean(
                item["metrics"][metric]
                for item in method_records
            )
            for metric in ["nDCG@10", "Recall@10", "MRR@10"]
        }

        latencies = sorted(
            item["latency_ms"]
            for item in method_records
        )

        summary[method]["mean_latency_ms"] = (
            statistics.mean(latencies)
        )

        summary[method]["p50_latency_ms"] = (
            statistics.median(latencies)
        )

    return summary


def main():
    queries = load_queries()[:PILOT_SIZE]
    qrels = load_qrels()

    model = SentenceTransformer(MODEL_NAME)
    conn = connect()
    cursor = conn.cursor()

    cursor.execute("SELECT DB_NAME()")
    assert cursor.fetchone()[0] == DATABASE

    records = []

    for index, query in enumerate(queries, start=1):
        qid = str(query["query_id"])
        text = query["text"]

        print(f"\n[{index}/{len(queries)}] Query ID: {qid}")
        print(text)

        # Query embedding is intentionally excluded from SQL latency.
        embedding_start = time.perf_counter()

        embedding = model.encode(
            text,
            normalize_embeddings=True,
        )

        embedding_ms = (
            time.perf_counter() - embedding_start
        ) * 1000

        vector_json = json.dumps(
            embedding.tolist(),
            separators=(",", ":"),
        )

        start = time.perf_counter()
        fts = search_fts(cursor, text)
        fts_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        dense = search_dense(cursor, vector_json)
        dense_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        hybrid = weighted_rrf(fts, dense)
        fusion_ms = (time.perf_counter() - start) * 1000

        relevant = qrels[qid]

        fts_metrics = metrics(
            [docid for docid, _ in fts],
            relevant,
        )

        dense_metrics = metrics(
            [docid for docid, _ in dense],
            relevant,
        )

        hybrid_metrics = metrics(
            [docid for docid, _ in hybrid],
            relevant,
        )

        records.append({
            "query_id": qid,
            "query": text,
            "embedding_ms": embedding_ms,
            "fts": {
                "metrics": fts_metrics,
                "latency_ms": fts_ms,
                "top10": fts[:10],
            },
            "dense": {
                "metrics": dense_metrics,
                "latency_ms": dense_ms,
                "top10": dense[:10],
            },
            "hybrid": {
                "metrics": hybrid_metrics,
                "latency_ms": fts_ms + dense_ms + fusion_ms,
                "top10": hybrid[:10],
            },
        })

        print(
            f"FTS={fts_metrics['nDCG@10']:.4f} "
            f"Dense={dense_metrics['nDCG@10']:.4f} "
            f"Hybrid={hybrid_metrics['nDCG@10']:.4f}"
        )

        print(
            f"Latency: FTS={fts_ms:.1f}ms "
            f"Dense={dense_ms:.1f}ms "
            f"Hybrid={fts_ms + dense_ms + fusion_ms:.1f}ms"
        )

    summary = summarize(records)

    result = {
        "configuration": {
            "database": DATABASE,
            "model": MODEL_NAME,
            "queries": len(queries),
            "candidate_k": CANDIDATE_K,
            "evaluation_k": EVAL_K,
            "rrf_k": RRF_K,
            "weights": {
                "fts": 0.5,
                "dense": 0.5,
            },
        },
        "summary": summary,
        "queries": records,
    }

    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing results: {OUTPUT}"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== PILOT SUMMARY ===")

    for method, values in summary.items():
        print(
            method.upper(),
            "nDCG@10=",
            round(values["nDCG@10"], 4),
            "Recall@10=",
            round(values["Recall@10"], 4),
            "MRR@10=",
            round(values["MRR@10"], 4),
            "Mean latency=",
            round(values["mean_latency_ms"], 2),
            "ms",
        )

    print("\nOutput:", OUTPUT)
    print("FIQA PILOT BENCHMARK: PASS")

    conn.close()


if __name__ == "__main__":
    main()
