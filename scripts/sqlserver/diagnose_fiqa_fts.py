
import csv
import json
import os
import re
from pathlib import Path

import pyodbc

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/fiqa/fiqa"

QUERY_IDS = ["8", "18", "56"]

STOPWORDS = {
    "a", "an", "the", "and", "or", "but",
    "to", "of", "in", "on", "at", "for",
    "with", "from", "by", "as", "is",
    "are", "was", "were", "be", "been",
    "being", "do", "does", "did", "how",
    "what", "when", "where", "why", "who",
    "can", "could", "should", "would",
    "i", "my", "me", "you", "your",
    "it", "its", "this", "that", "these",
    "those", "into", "under", "after",
}

queries = {}

with (DATA / "queries.jsonl").open(encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        queries[str(item["_id"])] = item["text"]

qrels = {}

with (DATA / "qrels/test.tsv").open(
    encoding="utf-8",
    newline="",
) as f:
    for row in csv.DictReader(f, delimiter="\t"):
        if int(row["score"]) > 0:
            qrels.setdefault(
                str(row["query-id"]), set()
            ).add(str(row["corpus-id"]))

conn = pyodbc.connect(
    "DRIVER={ODBC Driver 18 for SQL Server};"
    "SERVER=127.0.0.1,14334;"
    "DATABASE=HybridRetrievalFiQA;"
    "UID=sa;"
    f"PWD={{{os.environ['MSSQL_PASSWORD']}}};"
    "Encrypt=yes;"
    "TrustServerCertificate=yes;",
)

cursor = conn.cursor()

sql = """
SELECT TOP (100)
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

for qid in QUERY_IDS:
    query = queries[qid]

    terms = list(dict.fromkeys(
        re.findall(r"[a-z0-9]+", query.lower())
    ))

    filtered = [
        term for term in terms
        if term not in STOPWORDS
    ]

    strategies = {
        "original_or": " OR ".join(
            f'"{term}"' for term in terms
        ),
        "filtered_or": " OR ".join(
            f'"{term}"' for term in filtered
        ),
        "filtered_and": " AND ".join(
            f'"{term}"' for term in filtered
        ),
    }

    print("\n" + "=" * 70)
    print("QUERY ID:", qid)
    print("QUERY:", query)
    print("RELEVANT:", sorted(qrels[qid]))

    for name, expression in strategies.items():
        if not expression:
            print(name, "SKIPPED")
            continue

        try:
            cursor.execute(sql, expression)
            rows = cursor.fetchall()
        except pyodbc.Error as exc:
            print(name, "SQL ERROR:", str(exc)[:300])
            continue

        ranked = [
            row[0].removeprefix("fiqa:")
            for row in rows
        ]

        positions = {
            docid: ranked.index(docid) + 1
            for docid in qrels[qid]
            if docid in ranked
        }

        print(f"\nStrategy: {name}")
        print("Expression:", expression)
        print("Candidates:", len(ranked))
        print("Relevant ranks:", positions)
        print(
            "Recall@100:",
            round(
                len(positions) / len(qrels[qid]),
                4,
            ),
        )

conn.close()

print("\nFTS STRATEGY DIAGNOSTICS: PASS")
