"""
Interview AI Engine — worker entry point.

Usage:
    python ai_engine/interview_worker.py

Starts the Interview FastAPI server on port 8001.
"""

import os
import sys
from pathlib import Path

# Windows: huggingface_hub caches models via symlinks, which fail with a privilege
# error (WinError 1314) unless Developer Mode is enabled. Disable symlinks (copy
# instead) so faster-whisper / HF model downloads work out of the box. Must be set
# before any huggingface_hub import.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Ensure ai_engine/ is on sys.path
_ai_engine_dir = str(Path(__file__).resolve().parent)
if _ai_engine_dir not in sys.path:
    sys.path.insert(0, _ai_engine_dir)

import uvicorn
from dotenv import load_dotenv

def _load_environment() -> None:
    engine_root = Path(__file__).resolve().parent
    project_root = engine_root.parent
    # Load least-specific first, then override with more-specific files. The
    # interview engine's own .env is loaded LAST with override=True so it is
    # authoritative over (a) a stale ambient/OS env var that would otherwise
    # silently shadow it — e.g. a leftover GROQ_API_KEY in the shell — and
    # (b) the shared server/.env. server/.env still provides values the engine
    # .env omits (e.g. DATABASE_URL). Mirrors server/src/config/env.ts.
    env_paths = [
        project_root / ".env",
        project_root / "server" / ".env",
        engine_root / ".env",
    ]
    for env_path in env_paths:
        if env_path.exists():
            load_dotenv(env_path, override=True)

if __name__ == "__main__":
    _load_environment()
    uvicorn.run(
        "interview.api:app",
        # Bind from env so the container is reachable over the Docker network.
        # Compose sets AI_ENGINE_HOST=0.0.0.0; default matches it (containerized
        # service) instead of the previous hardcoded 127.0.0.1, which only listened
        # on the container loopback and broke server -> engine connectivity.
        host=os.getenv("AI_ENGINE_HOST", "0.0.0.0"),
        # Use a DEDICATED port var (default 8001). The shared AI_ENGINE_PORT is set
        # to 8000 in ai_engine/.env for the screening engine; reading it here made
        # the interview engine collide with screening on :8000 in local dev.
        port=int(os.getenv("INTERVIEW_AI_ENGINE_PORT", "8001")),
        reload=False,
        log_level="info",
    )
