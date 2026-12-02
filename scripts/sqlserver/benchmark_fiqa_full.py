import argparse
import csv
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from benchmark_fiqa_pilot import (
    ROOT,
    DATABASE,
    MODEL_NAME,
    CANDIDATE_K,
    RRF_K,
    connect,
    search_fts,
    search_dense,
    metrics,
)

DATA = ROOT / "data/fiqa/fiqa"
OUT = ROOT / "results/fiqa_sqlserver/full"

METHODS = ("contains", "freetext", "dense", "hybrid")
WEIGHTS = [round(i / 10, 1) for i in range(11)]

SCHEMA_VERSION = 1


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")

    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())

    os.replace(temp, path)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def load_split(split):
    query_file = DATA / "queries.jsonl"
    qrels_file = DATA / "qrels" / f"{split}.tsv"

    query_map = {}

    with query_file.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            query_map[str(item["_id"])] = item["text"]

    qrels = {}

    with qrels_file.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid = str(row["query-id"])
            docid = str(row["corpus-id"])
            score = int(row["score"])

            qrels.setdefault(qid, {})[docid] = score

    queries = []

    for qid in sorted(qrels, key=lambda x: int(x)):
        if qid not in query_map:
            raise RuntimeError(f"Missing query: {qid}")

        queries.append({
            "query_id": qid,
            "text": query_map[qid],
        })

    return queries, qrels, {
        "queries_sha256": sha256(query_file),
        "qrels_sha256": sha256(qrels_file),
    }


def search_freetext(cursor, query):
    sql = f"""
    SELECT TOP ({CANDIDATE_K})
        d.source,
        ft.[RANK]
    FROM FREETEXTTABLE(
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

    cursor.execute(sql, query)

    return [
        (
            row[0].removeprefix("fiqa:"),
            float(row[1]),
        )
        for row in cursor.fetchall()
    ]


def weighted_rrf(lexical, dense, lexical_weight):
    scores = {}

    for rank, (docid, _) in enumerate(lexical, start=1):
        scores[docid] = scores.get(docid, 0.0) + (
            lexical_weight / (RRF_K + rank)
        )

    for rank, (docid, _) in enumerate(dense, start=1):
        scores[docid] = scores.get(docid, 0.0) + (
            (1.0 - lexical_weight) / (RRF_K + rank)
        )

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0]),
    )


def ranked_ids(results):
    return [docid for docid, _ in results]


def evaluate(results, relevant):
    ranked = ranked_ids(results)

    values = metrics(ranked, relevant)

    relevant_ids = {
        docid
        for docid, score in relevant.items()
        if score > 0
    }

    hits100 = len(
        relevant_ids.intersection(ranked[:100])
    )

    values["Recall@100"] = (
        hits100 / len(relevant_ids)
        if relevant_ids else 0.0
    )

    return values


def percentile(values, p):
    return float(np.percentile(values, p))


def summarize(records, qrels, weight):
    output = {}

    for method in METHODS:
        metric_rows = []
        latencies = []

        for record in records:
            qid = record["query_id"]

            if method == "hybrid":
                results = weighted_rrf(
                    record["freetext"]["results"],
                    record["dense"]["results"],
                    weight,
                )

                latency = (
                    record["freetext"]["latency_ms"]
                    + record["dense"]["latency_ms"]
                )
            else:
                results = record[method]["results"]
                latency = record[method]["latency_ms"]

            metric_rows.append(
                evaluate(results, qrels[qid])
            )

            latencies.append(latency)

        output[method] = {
            key: statistics.mean(row[key] for row in metric_rows)
            for key in (
                "nDCG@10",
                "Recall@10",
                "Recall@100",
                "MRR@10",
            )
        }

        output[method].update({
            "mean_latency_ms": statistics.mean(latencies),
            "p50_latency_ms": percentile(latencies, 50),
            "p95_latency_ms": percentile(latencies, 95),
        })

    return output


def tune_weight(records, qrels):
    rows = []

    for weight in WEIGHTS:
        ndcgs = []

        for record in records:
            qid = record["query_id"]

            fused = weighted_rrf(
                record["freetext"]["results"],
                record["dense"]["results"],
                weight,
            )

            ndcgs.append(
                evaluate(fused, qrels[qid])["nDCG@10"]
            )

        rows.append({
            "lexical_weight": weight,
            "dense_weight": round(1.0 - weight, 1),
            "nDCG@10": statistics.mean(ndcgs),
        })

    # Deterministic tie-breaking: prefer lower lexical weight.
    best = max(
        rows,
        key=lambda x: (
            x["nDCG@10"],
            -x["lexical_weight"],
        ),
    )

    return rows, best


def validate_run_metadata(split, fingerprints):
    OUT.mkdir(parents=True, exist_ok=True)

    path = OUT / f"{split}_manifest.json"

    expected = {
        "schema_version": SCHEMA_VERSION,
        "split": split,
        "database": DATABASE,
        "model": MODEL_NAME,
        "candidate_k": CANDIDATE_K,
        "rrf_k": RRF_K,
        "retrievers": [
            "CONTAINSTABLE_OR",
            "FREETEXTTABLE",
            "VECTOR_DISTANCE_COSINE_EXACT",
        ],
        **fingerprints,
    }

    if path.exists():
        actual = json.loads(path.read_text(encoding="utf-8"))

        if actual != expected:
            raise RuntimeError(
                f"Existing run configuration mismatch: {path}"
            )
    else:
        atomic_json(path, expected)


def load_completed(path):
    if not path.exists():
        return {}

    completed = {}

    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            item = json.loads(line)
            qid = str(item["query_id"])

            if qid in completed:
                raise RuntimeError(f"Duplicate query: {qid}")

            completed[qid] = item

    return completed


def collect(split, queries, fingerprints):
    validate_run_metadata(split, fingerprints)

    path = OUT / f"{split}_runs.jsonl"
    completed = load_completed(path)

    expected_ids = {q["query_id"] for q in queries}

    if not set(completed).issubset(expected_ids):
        raise RuntimeError("Unexpected query IDs in resume file")

    print(f"Resume: {len(completed)}/{len(queries)} completed")

    if len(completed) == len(queries):
        return completed

    model = SentenceTransformer(MODEL_NAME)
    conn = connect()

    try:
        cursor = conn.cursor()

        cursor.execute("SELECT DB_NAME()")

        if cursor.fetchone()[0] != DATABASE:
            raise RuntimeError("Wrong SQL Server database")

        with path.open("a", encoding="utf-8") as f:
            for index, query in enumerate(queries, start=1):
                qid = query["query_id"]

                if qid in completed:
                    continue

                text = query["text"]

                start = time.perf_counter()

                embedding = model.encode(
                    text,
                    normalize_embeddings=True,
                )

                embedding_ms = (
                    time.perf_counter() - start
                ) * 1000

                vector_json = json.dumps(
                    embedding.tolist(),
                    separators=(",", ":"),
                )

                result = {
                    "query_id": qid,
                    "query": text,
                    "embedding_ms": embedding_ms,
                }

                for name, function, argument in (
                    ("contains", search_fts, text),
                    ("freetext", search_freetext, text),
                    ("dense", search_dense, vector_json),
                ):
                    start = time.perf_counter()

                    candidates = function(cursor, argument)

                    latency_ms = (
                        time.perf_counter() - start
                    ) * 1000

                    result[name] = {
                        "results": candidates,
                        "latency_ms": latency_ms,
                    }

                # One completed query per line.
                f.write(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ) + "\n"
                )

                f.flush()
                os.fsync(f.fileno())

                completed[qid] = result

                print(
                    f"[{index}/{len(queries)}] "
                    f"QID={qid} "
                    f"FTS={result['contains']['latency_ms']:.1f}ms "
                    f"FREE={result['freetext']['latency_ms']:.1f}ms "
                    f"DENSE={result['dense']['latency_ms']:.1f}ms",
                    flush=True,
                )

    finally:
        conn.close()

    return completed


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        required=True,
    )

    args = parser.parse_args()

    split = args.split

    queries, qrels, fingerprints = load_split(split)

    print(f"=== FIQA {split.upper()} BENCHMARK ===")
    print("Queries:", len(queries))
    print("Database:", DATABASE)
    print("Model:", MODEL_NAME)

    if split == "test":
        config_path = OUT / "selected_config.json"

        if not config_path.exists():
            raise RuntimeError(
                "Run DEV first to select the RRF weight"
            )

        config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        weight = float(config["lexical_weight"])
    else:
        weight = None

    completed = collect(split, queries, fingerprints)

    records = [
        completed[q["query_id"]]
        for q in queries
    ]

    if split == "dev":
        weight_rows, best = tune_weight(records, qrels)

        weight = best["lexical_weight"]

        atomic_json(
            OUT / "dev_weight_search.json",
            weight_rows,
        )

        selected = {
            "lexical_method": "FREETEXTTABLE",
            "dense_method": MODEL_NAME,
            "lexical_weight": weight,
            "dense_weight": 1.0 - weight,
            "rrf_k": RRF_K,
            "candidate_k": CANDIDATE_K,
            "selection_metric": "DEV_nDCG@10",
            "dev_nDCG@10": best["nDCG@10"],
            "dev_qrels_sha256": fingerprints["qrels_sha256"],
        }

        config_path = OUT / "selected_config.json"

        if config_path.exists():
            old = json.loads(
                config_path.read_text(encoding="utf-8")
            )

            if old != selected:
                raise RuntimeError(
                    "Selected config already exists and differs"
                )
        else:
            atomic_json(config_path, selected)

        print("\nBest DEV weight:", weight)

    summary = summarize(records, qrels, weight)

    output = {
        "split": split,
        "queries": len(queries),
        "lexical_weight": weight,
        "summary": summary,
        "latency_note": (
            "Retriever latencies include SQL execution and result "
            "fetching. Query embedding is excluded. Hybrid latency "
            "is FREETEXT + Dense SQL latency and excludes fusion "
            "computation. Retrieval executes sequentially."
        ),
    }

    summary_path = OUT / f"{split}_summary.json"

    if summary_path.exists():
        old = json.loads(
            summary_path.read_text(encoding="utf-8")
        )

        if old != output:
            raise RuntimeError(
                f"Refusing to overwrite changed summary: {summary_path}"
            )
    else:
        atomic_json(summary_path, output)

    print("\n=== SUMMARY ===")

    for method, values in summary.items():
        print(
            f"{method:>10} "
            f"nDCG@10={values['nDCG@10']:.4f} "
            f"R@10={values['Recall@10']:.4f} "
            f"R@100={values['Recall@100']:.4f} "
            f"MRR@10={values['MRR@10']:.4f} "
            f"p50={values['p50_latency_ms']:.1f}ms "
            f"p95={values['p95_latency_ms']:.1f}ms"
        )

    print("\nOutput:", summary_path)
    print(f"FIQA {split.upper()} BENCHMARK: PASS")


if __name__ == "__main__":
    main()
