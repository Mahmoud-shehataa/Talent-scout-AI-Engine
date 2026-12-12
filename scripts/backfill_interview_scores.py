"""
One-time backfill: recompute all interview scores onto the new 0–1 scale.

Run AFTER deploying the scoring fixes:

    cd ai_engine
    python scripts/backfill_interview_scores.py

It re-runs the standard compute pipeline for every (hr_id, job_id, user_id) that
already has a VideoProcessing row. The pipeline is idempotent — it overwrites
the aggregate scores and replaces the per-question child rows — so this script
is safe to re-run.

Heavy: this performs full-length transcription + LLM relevance scoring for every
candidate, so it consumes compute and LLM quota proportional to the number of
candidates × answers.
"""

import asyncio
import logging
import sys
from pathlib import Path

# Ensure the ai_engine directory is importable as the package root.
_ai_engine_dir = str(Path(__file__).resolve().parent.parent)
if _ai_engine_dir not in sys.path:
    sys.path.insert(0, _ai_engine_dir)

from dotenv import load_dotenv

# Mirror interview_worker._load_environment: DATABASE_URL lives in server/.env.
_engine_root = Path(_ai_engine_dir)
_project_root = _engine_root.parent
for _env_path in (
    _engine_root / ".env",
    _project_root / ".env",
    _project_root / "server" / ".env",
):
    if _env_path.exists():
        load_dotenv(_env_path, override=False)
load_dotenv()  # also check cwd

from sqlalchemy.future import select

from interview.ai.model_registry import model_registry
from interview.db.Models import HrModel
from interview.db.database import SessionLocal
from interview.hr.service import _compute_scores_task

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("backfill")


async def main() -> None:
    async with SessionLocal() as db:
        rows = (await db.execute(select(HrModel.VideoProcessing))).scalars().all()
        targets = [(r.user_id, r.job_id, r.hr_id) for r in rows]

    logger.info("Backfill: %d candidate(s) to recompute.", len(targets))
    if not targets:
        return

    if not model_registry._loaded:
        logger.info("Loading AI models (this can take a while)...")
        model_registry.load_all()

    ok = 0
    failed = 0
    for index, (user_id, job_id, hr_id) in enumerate(targets, start=1):
        logger.info(
            "[%d/%d] recomputing user=%s job=%s", index, len(targets), user_id, job_id
        )
        try:
            await _compute_scores_task(user_id, job_id, hr_id)
            ok += 1
        except Exception:
            failed += 1
            logger.exception("Recompute failed for user=%s job=%s", user_id, job_id)

    logger.info("Backfill complete: %d succeeded, %d failed.", ok, failed)


if __name__ == "__main__":
    asyncio.run(main())
