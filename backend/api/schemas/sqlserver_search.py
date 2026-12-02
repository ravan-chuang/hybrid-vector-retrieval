from pydantic import BaseModel, Field


class SQLServerSearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Natural-language or keyword search query",
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
    )


class SQLServerLexicalResult(BaseModel):
    document_id: int
    external_id: str
    content: str
    score: float
    rank: int


class SQLServerLexicalResponse(BaseModel):
    query: str
    method: str
    top_k: int
    retrieval_ms: float
    total_ms: float
    results: list[SQLServerLexicalResult]


class SQLServerVectorResult(BaseModel):
    document_id: int
    external_id: str
    content: str
    distance: float
    similarity: float
    rank: int


class SQLServerVectorResponse(BaseModel):
    query: str
    method: str
    top_k: int
    embedding_ms: float
    retrieval_ms: float
    total_ms: float
    results: list[SQLServerVectorResult]
