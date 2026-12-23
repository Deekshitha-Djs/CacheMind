
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.cache.semantic_cache import SemanticCache
from app.routes.cache_routes import router as cache_router
from app.services.gemini_service import GeminiService

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BACKEND_DIR / ".env")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.cache = SemanticCache()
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