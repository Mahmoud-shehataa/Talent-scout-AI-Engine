from sqlalchemy import Column, ForeignKey, Integer, String, PrimaryKeyConstraint, Float
from sqlalchemy.orm import relationship
from interview.db.database import Base

class Job(Base):
    __tablename__ = "interview_jobs"

    id = Column(Integer, primary_key=True, index=True)

    HRId = Column(Integer, ForeignKey("interview_hr.id"), index=True)

    title = Column(String, nullable=False)
    description = Column(String, nullable=False)
    salary = Column(Float, nullable=False)
    company = Column(String, nullable=False)
    job_type = Column(String, nullable=False)
    skills = Column(String, nullable=False)
    requirements = Column(String, nullable=False)

    videos_processing = relationship("VideoProcessing", back_populates="job")
    questions = relationship("JobQuestion", back_populates="job", cascade="all, delete")
    hr = relationship("HR", back_populates="jobs")



class JobQuestion(Base):
    __tablename__ = "interview_questions"

    id = Column(Integer, primary_key=True, index=True)
    question = Column(String, nullable=False)
    job_id = Column(Integer, ForeignKey("interview_jobs.id"), nullable=False)


    job = relationship("Job", back_populates="questions")