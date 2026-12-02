from backend.api.config import (
    DB_POOL_MAX_SIZE,
    DB_POOL_MIN_SIZE,
)
from backend.api.sqlserver_pool import SQLServerPool


def create_connection_pool() -> SQLServerPool:
    return SQLServerPool(
        min_size=DB_POOL_MIN_SIZE,
        max_size=DB_POOL_MAX_SIZE,
    )
