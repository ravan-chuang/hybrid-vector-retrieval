import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer

from backend.api import runtime
from backend.api.config import MODEL_NAME
from backend.api.database import create_connection_pool
from backend.api.routers.sqlserver_search import router as search_router
from backend.api.routers.documents import router as documents_router
from backend.api.routers.tags import router as tags_router
from backend.api.routers.sqlserver_statistics import router as statistics_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
    )

    model.encode(
        "warmup",
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    runtime.set_model(model)

    pool = create_connection_pool()
    runtime.set_db_pool(pool)

    print("SQL Server connection pool ready.")

    try:
        yield
    finally:
        pool.close()
        runtime.set_db_pool(None)
        runtime.set_model(None)


app = FastAPI(
    title="Hybrid Vector Retrieval — SQL Server 2025",
    description=(
        "SQL Server native Full-Text Search, "
        "Exact Vector Search, and Weighted RRF."
    ),
    version="0.8.0",
    lifespan=lifespan,
)

app.include_router(search_router)
app.include_router(documents_router)
app.include_router(tags_router)
app.include_router(statistics_router)

cors_origins = os.getenv(
    "RETRIEVAL_CORS_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in cors_origins.split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
