import os
import sys

import pyodbc


def main():
    password = os.getenv("MSSQL_PASSWORD")

    if not password:
        print("ERROR: MSSQL_PASSWORD is not set.")
        sys.exit(1)

    driver = "ODBC Driver 18 for SQL Server"

    connection_string = (
        f"DRIVER={{{driver}}};"
        "SERVER=127.0.0.1,14333;"
        "DATABASE=HybridRetrieval;"
        "UID=sa;"
        f"PWD={{{password}}};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;"
        "Connection Timeout=5;"
    )

    try:
        conn = pyodbc.connect(connection_string, autocommit=True)

        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    DB_NAME(),
                    @@VERSION
            """)

            database_name, version = cur.fetchone()

            print("Connection successful.")
            print("Database:", database_name)
            print("SQL Server:", version.splitlines()[0])

            cur.execute("""
                SELECT COUNT(*)
                FROM sys.tables
                WHERE is_ms_shipped = 0
            """)

            print("User tables:", cur.fetchone()[0])

            cur.execute("""
                SELECT COUNT(*)
                FROM sys.views
                WHERE is_ms_shipped = 0
            """)

            print("User views:", cur.fetchone()[0])

        conn.close()

    except pyodbc.Error as exc:
        print("Connection failed.")
        print(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
