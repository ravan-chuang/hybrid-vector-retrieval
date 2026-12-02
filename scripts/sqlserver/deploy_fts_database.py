import os
import re
from pathlib import Path

import pyodbc


ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "database" / "sqlserver"

FILES = [
    "01_schema.sql",
    "02_views.sql",
    "03_triggers.sql",
    "05_fulltext.sql",
]

SERVER = "127.0.0.1,14334"
DATABASE = "HybridRetrieval"


def connection_string(database):
    return (
        "DRIVER={ODBC Driver 18 for SQL Server};"
        f"SERVER={SERVER};"
        f"DATABASE={database};"
        "UID=sa;"
        f"PWD={os.environ['MSSQL_PASSWORD']};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;"
        "Connection Timeout=15;"
    )


def split_batches(sql):
    return [
        batch.strip()
        for batch in re.split(
            r"(?im)^\s*GO\s*(?:--[^\n]*)?$",
            sql,
        )
        if batch.strip()
    ]


def main():
    print("TARGET:", SERVER)
    print("DATABASE:", DATABASE)

    if SERVER != "127.0.0.1,14334":
        raise RuntimeError("Unsafe deployment target")

    conn = pyodbc.connect(
        connection_string("master"),
        autocommit=True,
    )

    try:
        for filename in FILES:
            path = SQL_DIR / filename
            sql = path.read_text(encoding="utf-8-sig")
            batches = split_batches(sql)

            print(f"\nDeploying {filename}: {len(batches)} batches")

            for number, batch in enumerate(batches, start=1):
                try:
                    cursor = conn.cursor()
                    cursor.execute(batch)

                    while cursor.nextset():
                        pass

                    cursor.close()

                except Exception:
                    print(
                        f"FAILED: {filename}, batch {number}"
                    )
                    raise

            print(f"PASS: {filename}")

        cursor = conn.cursor()
        cursor.execute("USE HybridRetrieval")

        cursor.execute("""
            SELECT
                OBJECT_NAME(object_id),
                is_enabled,
                change_tracking_state_desc
            FROM sys.fulltext_indexes
            WHERE object_id =
                OBJECT_ID(N'dbo.document_chunks')
        """)

        row = cursor.fetchone()

        if row is None:
            raise RuntimeError(
                "Full-Text Index was not created."
            )

        print("\n=== FULL-TEXT INDEX ===")
        print(
            "Table:", row[0],
            "| Enabled:", row[1],
            "| Tracking:", row[2],
        )

        print("\nSQL SERVER FTS DEPLOYMENT: PASS")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
