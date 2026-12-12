"""
interview/db/Models/AnswerResultModel.py

Per-question interview results, stored one row per answer. This replaces the
fixed `summarized_text1..3 / relevance1..3 / emotion1..3` columns on
`interview_video_processing`, which hard-capped a candidate at 3 questions.

The AI engine has no migration framework — tables are created by
`Base.metadata.create_all` on startup, which can create NEW tables but cannot
alter existing ones. So per-question results live in this additive child table;
the legacy columns are kept for backward compatibility (read path falls back to
them for records written before this table existed).
"""

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)

from interview.db.database import Base


class InterviewAnswerResult(Base):
    __tablename__ = "interview_answer_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(Integer, ForeignKey("interview_jobs.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("interview_candidates.id"), nullable=False, index=True)
    question_id = Column(Integer, ForeignKey("interview_questions.id"), nullable=True, index=True)

    # 1-based ordinal, used as a fallback join key when question_id is unknown.
    question_index = Column(Integer)

    summarized_text = Column(Text)
    relevance = Column(Float, default=0.0)  # normalized 0–1
    justification = Column(Text)  # one-line LLM rationale for the relevance score
    emotion = Column(String)
    degraded = Column(Boolean, default=False)
    warnings = Column(Text)  # JSON-encoded list

    __table_args__ = (
        UniqueConstraint("job_id", "user_id", "question_id", name="uq_answer_jobuserq"),
    )
