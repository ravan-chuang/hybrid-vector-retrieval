import os
import re
from pathlib import Path

import pyodbc

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "database/sqlserver/fiqa"

SERVER = "127.0.0.1,14334"
DATABASE = "HybridRetrievalFiQA"

FILES = [
    "01_schema.sql",
    "02_views.sql",
    "03_triggers.sql",
    "05_fulltext.sql",
]


def connect(database):
    password = os.environ.get("MSSQL_PASSWORD")

    if not password:
        raise RuntimeError("MSSQL_PASSWORD is not set")

    return pyodbc.connect(
        "DRIVER={ODBC Driver 18 for SQL Server};"
        f"SERVER={SERVER};"
        f"DATABASE={database};"
        "UID=sa;"
        f"PWD={{{password}}};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;",
        autocommit=True,
    )


def split_batches(sql):
    return [
        batch.strip()
        for batch in re.split(r"(?im)^\s*GO\s*$", sql)
        if batch.strip()
    ]


def main():
    print(f"Target database: {DATABASE}")
    print(f"Target server: {SERVER}")

    if DATABASE == "HybridRetrieval":
        raise RuntimeError("Refusing to modify demo database")

    with connect("master") as conn:
        cursor = conn.cursor()

        for filename in FILES:
            path = SQL_DIR / filename
            sql = path.read_text(encoding="utf-8")

            print(f"Deploying: {filename}")

            for batch in split_batches(sql):
                cursor.execute(batch)

            print(f"PASS: {filename}")

    with connect(DATABASE) as conn:
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT
                DB_NAME(),
                COUNT(*)
            FROM sys.tables
            WHERE schema_id = SCHEMA_ID('dbo')
            """
        )

        database_name, table_count = cursor.fetchone()

        print("Database:", database_name)
        print("Tables:", table_count)

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM sys.fulltext_indexes
            """
        )

        print("Full-text indexes:", cursor.fetchone()[0])

    print("FIQA DATABASE DEPLOYMENT: PASS")


if __name__ == "__main__":
    main()
