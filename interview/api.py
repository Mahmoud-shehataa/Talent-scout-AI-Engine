"""
Interview Engine — FastAPI application entry point.

Runs on port 8001, separate from the main screening AI engine (port 8000).
"""

import hmac
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Windows: disable huggingface_hub symlink caching (privilege error) before any
# HF import, so faster-whisper / HF model downloads work without Developer Mode.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.status import HTTP_403_FORBIDDEN

# Ensure the ai_engine directory is on sys.path so `interview.*` imports resolve
_ai_engine_dir = str(Path(__file__).resolve().parent.parent)
if _ai_engine_dir not in sys.path:
    sys.path.insert(0, _ai_engine_dir)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
load_dotenv()  # also check cwd

from interview.ai.model_registry import model_registry
from interview.db.database import Base, engine
from interview.hr.routes import hr_router
from interview.job.routes import job_router
from interview.user.routes import user_router

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# ── Internal API Key validation ──
# Matches the pattern used by the screening AI engine (ai_engine/api.py).
# The key must match the INTERNAL_API_KEY set on the backend server.
_INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY", "")
_API_KEY_HEADER = "X-Internal-Token"
# Paths that skip authentication (health probes, static files)
_PUBLIC_PATHS = frozenset(["/health", "/openapi.json", "/docs", "/redoc"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create DB tables and preload AI models on startup."""
    app.state.db_ready = False
    if not _INTERNAL_API_KEY:
        logger.warning(
            "INTERNAL_API_KEY is not set. The interview engine will reject all "
            "authenticated requests. Set INTERNAL_API_KEY in your .env file."
        )

    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            # create_all never ALTERs existing tables, so add newer columns
            # idempotently for databases created before they existed.
            await conn.exec_driver_sql(
                "ALTER TABLE interview_video_processing "
                "ADD COLUMN IF NOT EXISTS overall_summary TEXT"
            )
        app.state.db_ready = True
        logger.info("Interview DB tables ensured.")
    except Exception as exc:
        logger.error(
            "Interview DB startup check failed; engine will continue in degraded mode: %s",
            exc,
        )
        logger.error("Database-dependent interview routes may fail until the DB is reachable.")

    # Load AI models (best-effort, degraded mode on failure)
    try:
        model_registry.load_all()
    except Exception:
        logger.exception("Failed to load AI models; running in degraded mode.")

    yield

    # Shutdown: release GPU memory
    try:
        model_registry.unload_all()
    except Exception:
        logger.exception("Error unloading AI models.")


app = FastAPI(
    title="Talent Scout — Interview AI Engine",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: only allow the backend server origin, not wildcard.
_allowed_origins = [
    origin.strip()
    for origin in os.getenv("INTERVIEW_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", _API_KEY_HEADER],
)


@app.middleware("http")
async def verify_internal_token(request: Request, call_next):
    """Validate X-Internal-Token on all non-public endpoints."""
    path = request.url.path.rstrip("/")

    # Allow health checks and docs without auth. Note: /uploads (recorded
    # candidate videos/audio) is intentionally NOT exempt — it contains PII and
    # is only ever read internally, so it must require the internal token.
    if path in _PUBLIC_PATHS:
        return await call_next(request)

    token = request.headers.get(_API_KEY_HEADER, "")
    if not _INTERNAL_API_KEY or not hmac.compare_digest(token, _INTERNAL_API_KEY):
        return JSONResponse(
            status_code=HTTP_403_FORBIDDEN,
            content={"detail": "Could not validate internal credentials"},
        )

    return await call_next(request)


# ── Routes ──
app.include_router(hr_router)
app.include_router(user_router, prefix="/user", tags=["User"])
app.include_router(job_router, prefix="/job", tags=["Job"])

# ── Static files for uploads ──
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")


@app.get("/health")
async def health(request: Request):
    return {
        "status": "ok" if getattr(request.app.state, "db_ready", False) else "degraded",
        "engine": "interview",
        "db_ready": getattr(request.app.state, "db_ready", False),
        "models_loaded": model_registry._loaded,
    }
