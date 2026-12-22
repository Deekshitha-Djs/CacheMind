from fastapi import APIRouter, Depends, Request

from app.cache.semantic_cache import SemanticCache
from app.models.schemas import (
    CacheStatsResponse,
    ClearCacheResponse,
    QueryRequest,
    QueryResponse,
    StoreRequest,
    StoreResponse,
)

router = APIRouter(prefix="/cache", tags=["Cache"])


def get_cache(request: Request) -> SemanticCache:
    return request.app.state.cache


@router.post("/query", response_model=QueryResponse)
def query_cache(
    payload: QueryRequest,
    cache: SemanticCache = Depends(get_cache),
) -> QueryResponse:
    result = cache.search(payload.question)

    if result is None:
        return QueryResponse(
            cache_hit=False,
            response=None,
            matched_question=None,
            similarity=None,
        )

    return QueryResponse(**result)


@router.post("/store", response_model=StoreResponse)
def store_in_cache(
    payload: StoreRequest,
    cache: SemanticCache = Depends(get_cache),
) -> StoreResponse:
    cache.store(payload.question, payload.response)

    return StoreResponse(
        message="Entry stored in cache successfully",
        question=payload.question,
        cached_entries=len(cache.cache),
    )


@router.get("/stats", response_model=CacheStatsResponse)
def get_cache_stats(
    cache: SemanticCache = Depends(get_cache),
) -> CacheStatsResponse:
    stats = cache.get_statistics()

    return CacheStatsResponse(
        **stats,
        cached_entries=len(cache.cache),
    )


@router.delete("", response_model=ClearCacheResponse)
def clear_cache(
    cache: SemanticCache = Depends(get_cache),
) -> ClearCacheResponse:
    cache.clear_cache()

    return ClearCacheResponse(
        message="Cache cleared successfully",
        cached_entries=len(cache.cache),
    )
