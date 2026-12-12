"""
Job/service.py
Renamed from: services.py  (to match the Hr and User module convention)

All job-related business logic: create, list, and retrieve jobs and questions.
"""

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy.orm import selectinload
from fastapi import HTTPException
from typing import List

from interview.db.Models.JobModels import Job, JobQuestion
from interview.db.Models.AnswerResultModel import InterviewAnswerResult
from interview.hr.defaults import resolve_hr_id
from interview.job.schemas import (
    JobCreate,
    JobDetailResponse,
    JobListingResponse,
    JobQuestionResponse,
    JobQuestionCreate,
)


async def create_job(db: AsyncSession, job_data: JobCreate) -> JobDetailResponse:
    """Insert a new Job row and return its details."""
    resolved_hr_id = await resolve_hr_id(db, explicit_hr_id=job_data.HRId)

    new_job = Job(
        title=job_data.title,
        description=job_data.description,
        HRId=resolved_hr_id,
        salary=job_data.salary,
        company=job_data.company,
        job_type=job_data.job_type,
        skills=job_data.skills,
        requirements=job_data.requirements,
    )
    db.add(new_job)
    await db.commit()
    await db.refresh(new_job)

    return JobDetailResponse(
        id=new_job.id,
        title=new_job.title,
        description=new_job.description,
        salary=new_job.salary,
        hrId=resolved_hr_id,
        company=new_job.company,
        job_type=new_job.job_type,
        skills=new_job.skills,
        requirements=new_job.requirements,
        questions=[],
    )


async def insert_questions(
    job_id: int, questions: List[JobQuestionCreate], db: AsyncSession
) -> None:
    """Bulk-insert job questions."""
    if questions:
        db.add_all([JobQuestion(job_id=job_id, question=q.question) for q in questions])
        await db.commit()


async def fetch_questions(job_id: int, db: AsyncSession) -> List[JobQuestionResponse]:
    """Fetch all questions for a given job."""
    result = await db.execute(
        select(JobQuestion).where(JobQuestion.job_id == job_id).order_by(JobQuestion.id)
    )
    return [
        JobQuestionResponse(id=q.id, job_id=q.job_id, question=q.question)
        for q in result.scalars().all()
    ]


async def sync_questions(
    job_id: int, questions: List[JobQuestionCreate], db: AsyncSession
) -> List[JobQuestionResponse]:
    """Replace a job's questions to match *questions*, in place.

    Recruiters can edit the question set after the AI interview job was first
    created; this keeps the engine in sync. Existing questions are updated by
    position so their IDs (and therefore any already-recorded videos / answer
    rows keyed on them) survive; extra questions are inserted and trailing
    surplus questions are removed. Dependent answer rows are cleared first so
    the interview_answer_results.question_id foreign key never blocks a delete.
    """
    job = (await db.execute(select(Job).where(Job.id == job_id))).scalar_one_or_none()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    existing = (
        await db.execute(
            select(JobQuestion)
            .where(JobQuestion.job_id == job_id)
            .order_by(JobQuestion.id)
        )
    ).scalars().all()

    incoming = [q.question for q in questions]

    # Update overlapping positions in place (preserves their IDs).
    for index, row in enumerate(existing):
        if index < len(incoming):
            row.question = incoming[index]

    # Insert any additional incoming questions.
    for text in incoming[len(existing):]:
        db.add(JobQuestion(job_id=job_id, question=text))

    # Remove trailing questions that no longer exist; clear their answer rows
    # first to satisfy the FK from interview_answer_results.question_id.
    surplus = existing[len(incoming):]
    if surplus:
        surplus_ids = [row.id for row in surplus]
        await db.execute(
            delete(InterviewAnswerResult).where(
                InterviewAnswerResult.question_id.in_(surplus_ids)
            )
        )
        for row in surplus:
            await db.delete(row)

    await db.commit()
    return await fetch_questions(job_id, db)


async def get_all_jobs(db: AsyncSession) -> List[JobListingResponse]:
    """Return all jobs (summary fields only)."""
    result = await db.execute(select(Job))
    return [
        JobListingResponse(
            id=job.id,
            title=job.title,
            company=job.company,
            salary=job.salary,
            job_type=job.job_type,
            description=job.description,
        )
        for job in result.scalars().all()
    ]


async def get_all_jobs_by_hr(hr_id: int, db: AsyncSession) -> List[JobListingResponse]:
    """Return all jobs posted by a specific HR user."""
    result = await db.execute(select(Job).where(Job.HRId == hr_id))
    return [
        JobListingResponse(
            id=job.id,
            title=job.title,
            company=job.company,
            salary=job.salary,
            job_type=job.job_type,
            description=job.description,
        )
        for job in result.scalars().all()
    ]


async def get_job_details(db: AsyncSession, job_id: int) -> JobDetailResponse:
    """Return full job details including all questions."""
    result = await db.execute(
        select(Job).options(selectinload(Job.questions)).filter(Job.id == job_id)
    )
    job = result.scalar_one_or_none()

    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return JobDetailResponse(
        id=job.id,
        title=job.title,
        company=job.company,
        salary=job.salary,
        hrId=job.HRId,
        job_type=job.job_type,
        description=job.description,
        skills=job.skills,
        requirements=job.requirements,
        questions=[
            JobQuestionResponse(id=q.id, job_id=q.job_id, question=q.question)
            for q in job.questions
        ],
    )
