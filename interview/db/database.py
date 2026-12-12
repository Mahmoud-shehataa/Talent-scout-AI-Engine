"""
Interview Engine — Async SQLAlchemy database connection.

Uses DATABASE_URL from the environment (Supabase PostgreSQL) instead of
the old POSTGRES_* individual variables.
"""

import os

from dotenv import load_dotenv
from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from typing_extensions import Annotated

load_dotenv()

# ── Build connection string ──────────────────────────────────────────────────
# Prefer INTERVIEW_DATABASE_URL, fall back to the shared DATABASE_URL.
_raw_url = (os.getenv("INTERVIEW_DATABASE_URL") or os.getenv("DATABASE_URL") or "").strip()

if not _raw_url:
    raise RuntimeError(
        "Interview engine: no database URL configured. Set INTERVIEW_DATABASE_URL "
        "(or DATABASE_URL) in ai_engine/.env or server/.env."
    )

# Convert the standard postgresql:// scheme to asyncpg driver
SQLALCHEMY_DATABASE_URL = _raw_url.replace(
    "postgresql://", "postgresql+asyncpg://", 1
)

# Strip sslmode= param (asyncpg uses `ssl=` instead)
if "sslmode=" in SQLALCHEMY_DATABASE_URL:
    import re
    SQLALCHEMY_DATABASE_URL = re.sub(r"[?&]sslmode=[^&]*", "", SQLALCHEMY_DATABASE_URL)

# Add asyncpg-compatible SSL
if "ssl=" not in SQLALCHEMY_DATABASE_URL:
    separator = "&" if "?" in SQLALCHEMY_DATABASE_URL else "?"
    SQLALCHEMY_DATABASE_URL += f"{separator}ssl=require"

# Keep the pool small so the interview engine doesn't exhaust Supabase's pooled
# client cap alongside the Node server + worker. `statement_cache_size=0` makes
# asyncpg compatible with the PgBouncer transaction pooler (port 6543).
engine = create_async_engine(
    SQLALCHEMY_DATABASE_URL,
    pool_size=int(os.getenv("INTERVIEW_DB_POOL_SIZE", "3") or 3),
    max_overflow=int(os.getenv("INTERVIEW_DB_MAX_OVERFLOW", "2") or 2),
    pool_pre_ping=True,
    pool_recycle=900,
    connect_args={
        "statement_cache_size": 0,
        "timeout": float(os.getenv("INTERVIEW_DB_CONN_TIMEOUT_SECONDS", "10") or 10),
    },
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    class_=AsyncSession,
)

Base = declarative_base()


async def get_db():
    async with SessionLocal() as db:
        yield db


db_dependency = Annotated[AsyncSession, Depends(get_db)]
