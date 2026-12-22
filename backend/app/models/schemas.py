from pydantic import BaseModel, ConfigDict, Field


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        ...,
        min_length=1,
        description="Question to search for in the semantic cache."
    )


class QueryResponse(BaseModel):
    cache_hit: bool
    response: str | None = None
    matched_question: str | None = None
    similarity: float | None = None


class StoreRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        ...,
        min_length=1,
        description="Question to store in the semantic cache."
    )
    response: str = Field(
        ...,
        min_length=1,
        description="Response associated with the question."
    )


class StoreResponse(BaseModel):
    message: str
    question: str
    cached_entries: int


class CacheStatsResponse(BaseModel):
    total_queries: int
    cache_hits: int
    cache_misses: int
    hit_rate: float
    cached_entries: int


class ClearCacheResponse(BaseModel):
    message: str
    cached_entries: int
