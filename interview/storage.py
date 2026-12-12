"""
interview/storage.py

Object storage for interview media (videos) backed by MinIO (S3-compatible).

Design
------
MinIO is the durable store for interview videos. The local ``uploads/`` directory
is only a transient cache, because the downstream AI pipeline (ffmpeg audio
extraction, OpenCV / DeepFace frame analysis) needs a real local file path and
cannot read from an S3 stream directly. So:

* on upload   → the video is streamed to MinIO (and also kept locally as cache);
* before use  → ``ensure_local`` guarantees a local copy exists, downloading it
                from MinIO on demand if the cache was wiped.

Candidate CVs are deliberately NOT handled here — those live in Supabase Storage,
uploaded by the Node server (``server/src/config/storage.ts``). This module is
interview videos only.

If MinIO is not configured (no ``MINIO_ENDPOINT``) or the ``minio`` package is
missing, every function degrades gracefully to pure local-disk behaviour, so
local dev and unit tests keep working unchanged.
"""

import logging
import os
from pathlib import Path
from threading import Lock

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("uploads")

_client = None
_client_lock = Lock()
_bucket_ready = False


def _endpoint_parts():
    """Return (host:port, secure) parsed from MINIO_ENDPOINT, or (None, False)."""
    raw = os.getenv("MINIO_ENDPOINT", "").strip()
    if not raw:
        return None, False
    secure = raw.startswith("https://")
    host = raw.split("://", 1)[-1].rstrip("/")
    return host, secure


def is_enabled() -> bool:
    """True only when MinIO is reachable-by-config AND the client lib is present."""
    host, _ = _endpoint_parts()
    if not host:
        return False
    if not (os.getenv("MINIO_ACCESS_KEY") and os.getenv("MINIO_SECRET_KEY")):
        return False
    try:
        import minio  # noqa: F401
    except ImportError:
        logger.warning(
            "MINIO_ENDPOINT is set but the `minio` package is not installed; "
            "falling back to local-disk video storage."
        )
        return False
    return True


def bucket() -> str:
    return os.getenv("MINIO_INTERVIEW_BUCKET", "talent-scout-interviews")


def _get_client():
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                from minio import Minio

                host, secure = _endpoint_parts()
                _client = Minio(
                    host,
                    access_key=os.getenv("MINIO_ACCESS_KEY"),
                    secret_key=os.getenv("MINIO_SECRET_KEY"),
                    secure=secure,
                )
    return _client


def ensure_bucket() -> None:
    """Create the interview-videos bucket if it does not exist (idempotent)."""
    global _bucket_ready
    if _bucket_ready:
        return
    client = _get_client()
    name = bucket()
    if not client.bucket_exists(name):
        client.make_bucket(name)
        logger.info("Created MinIO bucket '%s' for interview videos.", name)
    _bucket_ready = True


def _object_key(local_path) -> str:
    """Map a local uploads path to its MinIO object key (the part under uploads/).

    e.g. uploads/12/34/videos/5.mp4 -> 12/34/videos/5.mp4
    """
    parts = Path(str(local_path).replace("\\", "/")).parts
    if "uploads" in parts:
        idx = len(parts) - 1 - parts[::-1].index("uploads")
        return "/".join(parts[idx + 1:])
    return "/".join(parts)


def upload_video(local_path) -> None:
    """Upload a locally-saved video to MinIO. No-op when MinIO is disabled.

    Raises on failure so the caller can surface a clear upload error rather than
    silently losing the durable copy.
    """
    if not is_enabled():
        return
    ensure_bucket()
    key = _object_key(local_path)
    _get_client().fput_object(bucket(), key, str(local_path), content_type="video/mp4")
    logger.info("Uploaded interview video to MinIO: %s/%s", bucket(), key)


def ensure_local(local_path) -> str:
    """Guarantee a local copy of the video exists, downloading from MinIO if the
    local cache is missing. Returns the (unchanged) local path string.

    Never raises: if the object cannot be fetched, the original caller still
    handles the missing-file case (HTTP 404 / per-video error) as before.
    """
    p = Path(str(local_path))
    if p.exists() or not is_enabled():
        return str(local_path)
    try:
        ensure_bucket()
        key = _object_key(local_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        _get_client().fget_object(bucket(), key, str(p))
        logger.info("Restored interview video from MinIO: %s/%s -> %s", bucket(), key, p)
    except Exception as exc:  # pragma: no cover - best-effort cache fill
        logger.error("Could not fetch video '%s' from MinIO: %s", local_path, exc)
    return str(local_path)
