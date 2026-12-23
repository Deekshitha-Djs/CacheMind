from fastapi import APIRouter, Depends, HTTPException, Request

from app.cache.semantic_cache import SemanticCache
from app.models.schemas import (
    CacheStatsResponse,
    ClearCacheResponse,
    QueryRequest,
    QueryResponse,
    StoreRequest,
    StoreResponse,
)
from app.services.gemini_service import (
    GeminiConfigurationError,
    GeminiService,
    GeminiServiceError,
)

router = APIRouter(prefix="/cache", tags=["Cache"])


def get_cache(request: Request) -> SemanticCache:
    return request.app.state.cache


def get_gemini_service(request: Request) -> GeminiService:
    return request.app.state.gemini_service


@router.post("/query", response_model=QueryResponse)
def query_cache(
    payload: QueryRequest,
    cache: SemanticCache = Depends(get_cache),
    gemini_service: GeminiService = Depends(get_gemini_service),
) -> QueryResponse:
    result = cache.search(payload.question)

    if result is not None:
        return QueryResponse(**result)

    try:
        generated_response = gemini_service.generate_response(payload.question)
    except GeminiConfigurationError:
        raise HTTPException(
            status_code=503,
            detail="Gemini API is not configured on the server.",
        ) from None
    except GeminiServiceError as exc:
        status_code = exc.status_code if exc.status_code == 429 else 502
        detail = (
            "Gemini API rate limit exceeded. Please try again later."
            if status_code == 429
            else "Failed to generate a response from Gemini."
        )
        raise HTTPException(status_code=status_code, detail=detail) from None

    if not isinstance(generated_response, str) or not generated_response.strip():
        raise HTTPException(
            status_code=502,
            detail="Gemini returned an empty or invalid response.",
        )

    cleaned_response = generated_response.strip()
    cache.store(payload.question, cleaned_response)

    return QueryResponse(
        cache_hit=False,
        response=cleaned_response,
        matched_question=None,
        similarity=None,
    )


@router.post("/store", response_model=StoreResponse)
def store_in_cache(
    payload: StoreRequest,
    cache: SemanticCache = Depends(get_cache),
) -> StoreResponse:
    result = cache.store(payload.question, payload.response)

    return StoreResponse(
        message="Entry stored in cache successfully",
        question=payload.question,
        cached_entries=result["cached_entries"],
    )


@router.get("/stats", response_model=CacheStatsResponse)
def get_cache_stats(
    cache: SemanticCache = Depends(get_cache),
) -> CacheStatsResponse:
    return CacheStatsResponse(**cache.get_statistics())


@router.delete("", response_model=ClearCacheResponse)
def clear_cache(
    cache: SemanticCache = Depends(get_cache),
) -> ClearCacheResponse:
    cache.clear_cache()

    return ClearCacheResponse(
        message="Cache cleared successfully",
        cached_entries=cache.get_statistics()["cached_entries"],
    )
