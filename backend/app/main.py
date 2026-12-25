
from contextlib import asynccontextmanager
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.cache.semantic_cache import SemanticCache
from app.database.cache_repository import CacheRepository
from app.routes.cache_routes import router as cache_router
from app.services.gemini_service import GeminiService

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BACKEND_DIR / "data" / "cachemind.db"
load_dotenv(dotenv_path=BACKEND_DIR / ".env")


def _resolve_db_path() -> Path:
    configured = os.getenv("CACHE_DB_PATH")
    if configured is None or not configured.strip():
        return DEFAULT_DB_PATH

    db_path = Path(configured.strip())
    if not db_path.is_absolute():
        return BACKEND_DIR / db_path
    return db_path


@asynccontextmanager
async def lifespan(app: FastAPI):
    repository = CacheRepository(_resolve_db_path())
    repository.initialize()
    app.state.cache_repository = repository
    app.state.cache = SemanticCache(repository=repository)
    app.state.gemini_service = GeminiService()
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