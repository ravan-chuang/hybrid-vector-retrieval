import argparse
import os
import re
import sys
from pathlib import Path

import pyodbc


ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "database" / "sqlserver"

SERVER = "127.0.0.1,14336"
DATABASE = "HybridRetrieval"

SQL_FILES = [
    "01_schema.sql",
    "02_views.sql",
    "03_triggers.sql",
    "05_fulltext.sql",
]


def split_batches(sql):
    return [
        batch.strip()
        for batch in re.split(
            r"(?im)^\s*GO\s*(?:--[^\n]*)?$",
            sql,
        )
        if batch.strip()
    ]


def connect(database="master"):
    password = os.environ.get("MSSQL_PASSWORD")

    if not password:
        raise RuntimeError("MSSQL_PASSWORD is required.")

    return pyodbc.connect(
        "DRIVER={ODBC Driver 18 for SQL Server};"
        f"SERVER={SERVER};"
        f"DATABASE={database};"
        "UID=sa;"
        f"PWD={password};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;"
        "Connection Timeout=15;",
        autocommit=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Initialize the dedicated demo database.",
    )
    args = parser.parse_args()

    print("Target server:", SERVER)
    print("Target database:", DATABASE)
    print("SQL files:", ", ".join(SQL_FILES))

    if not args.apply:
        print("DRY RUN: No database changes performed.")
        return

    with connect("master") as conn:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT DB_ID(?)",
            DATABASE,
        )

        if cursor.fetchone()[0] is not None:
            raise RuntimeError(
                "Target database already exists. "
                "Refusing to modify it."
            )

        cursor.execute(
            "SELECT CONVERT(INT, SERVERPROPERTY('IsFullTextInstalled'))"
        )

        if cursor.fetchone()[0] != 1:
            raise RuntimeError(
                "SQL Server Full-Text Search is not installed."
            )

        for filename in SQL_FILES:
            path = SQL_DIR / filename
            sql = path.read_text(encoding="utf-8-sig")
            batches = split_batches(sql)

            print(f"\nDeploying {filename}")

            for index, batch in enumerate(batches, 1):
                try:
                    cursor.execute(batch)

                    while cursor.nextset():
                        pass

                    print(f"  Batch {index}: PASS")

                except Exception:
                    print(
                        f"  Batch {index}: FAILED",
                        file=sys.stderr,
                    )
                    raise

        cursor.execute("USE HybridRetrieval")

        cursor.execute("""
            SELECT COUNT(*)
            FROM sys.fulltext_indexes
            WHERE object_id = OBJECT_ID(N'dbo.document_chunks')
        """)

        if cursor.fetchone()[0] != 1:
            raise RuntimeError(
                "Full-Text Index verification failed."
            )

        print("\nDATABASE INITIALIZATION: PASS")


if __name__ == "__main__":
    main()
