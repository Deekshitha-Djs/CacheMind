
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.cache.semantic_cache import SemanticCache
from app.routes.cache_routes import router as cache_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.cache = SemanticCache()
    yield


# Initialize the CacheMind API
app = FastAPI(
    title="CacheMind API",
    description="Intelligent Semantic Caching for LLM Applications",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS for our React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cache_router)

@app.get("/")
def home():
    return {
        "project": "CacheMind",
        "description": "Intelligent Semantic Caching for LLM Applications",
        "status": "Development in progress"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "CacheMind"
    }