import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv


def _load_environment() -> None:
    engine_root = Path(__file__).resolve().parent
    project_root = engine_root.parent
    env_paths = [
        engine_root / ".env",
        project_root / ".env",
        project_root / "server" / ".env",
    ]
    for env_path in env_paths:
        if env_path.exists():
            load_dotenv(env_path, override=False)


def main():
    _load_environment()
    host = os.getenv("AI_ENGINE_HOST", "0.0.0.0")
    port = int(os.getenv("AI_ENGINE_PORT", "8000"))
    reload_enabled = os.getenv("AI_ENGINE_RELOAD", "false").lower() == "true"

    uvicorn.run("api:app", host=host, port=port, reload=reload_enabled)


if __name__ == "__main__":
    main()
