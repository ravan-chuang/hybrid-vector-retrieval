import os

# SQL Server 2025 configuration
MSSQL_SERVER = os.getenv("MSSQL_SERVER", "127.0.0.1,14333")
MSSQL_DATABASE = os.getenv("MSSQL_DATABASE", "HybridRetrieval")
MSSQL_USER = os.getenv("MSSQL_USER", "sa")

# Model configuration
MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
SEARCH_TABLE = "msmarco_full_documents"
EMBEDDING_DIMENSION = 384

# Connection pool
DB_POOL_MIN_SIZE = 2
DB_POOL_MAX_SIZE = 10
