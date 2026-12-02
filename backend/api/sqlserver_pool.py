import os
import queue
import threading
from contextlib import contextmanager

import pyodbc


class SQLServerPool:
    def __init__(self, min_size=2, max_size=10):
        self.min_size = min_size
        self.max_size = max_size
        self._available = queue.LifoQueue(maxsize=max_size)
        self._lock = threading.Lock()
        self._created = 0
        self._closed = False

        password = os.getenv("MSSQL_PASSWORD")
        if not password:
            raise RuntimeError("MSSQL_PASSWORD is not set.")

        server = os.getenv("MSSQL_SERVER", "127.0.0.1,14333")
        database = os.getenv("MSSQL_DATABASE", "HybridRetrieval")
        user = os.getenv("MSSQL_USER", "sa")

        self._connection_string = (
            "DRIVER={ODBC Driver 18 for SQL Server};"
            f"SERVER={server};"
            f"DATABASE={database};"
            f"UID={user};"
            f"PWD={{{password}}};"
            "Encrypt=yes;"
            "TrustServerCertificate=yes;"
            "Connection Timeout=5;"
        )

        # Avoid an additional pooling layer.
        pyodbc.pooling = False

        for _ in range(min_size):
            conn = self._connect()
            self._available.put(conn)
            self._created += 1

    def _connect(self):
        return pyodbc.connect(
            self._connection_string,
            autocommit=False,
        )

    @contextmanager
    def connection(self):
        conn = None

        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Connection pool is closed.")

                if self._available.empty() and self._created < self.max_size:
                    conn = self._connect()
                    self._created += 1

            if conn is None:
                conn = self._available.get(timeout=30)

            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

        finally:
            if conn is not None:
                if self._closed:
                    conn.close()
                else:
                    self._available.put(conn)

    def close(self):
        with self._lock:
            self._closed = True

        while not self._available.empty():
            conn = self._available.get_nowait()
            conn.close()
