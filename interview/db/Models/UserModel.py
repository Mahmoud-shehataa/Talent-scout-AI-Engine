from sqlalchemy import Column, ForeignKey, Integer, String, PrimaryKeyConstraint
from sqlalchemy.orm import relationship
from interview.db.database import Base
from interview.db.Models.JobModels import Job

class User(Base):
    __tablename__ = 'interview_candidates'

    id = Column(Integer, primary_key=True, index=True)
    jobId = Column(Integer, ForeignKey('interview_jobs.id'), nullable=False)
    first_name = Column(String)
    last_name = Column(String)
    email = Column(String)
    phone = Column(String)
    gender = Column(String)
    degree = Column(String)
    status = Column(String)
    CV_FilePath = Column(String)

    videos = relationship("UserVideo", back_populates="user")
    videos_processing = relationship("VideoProcessing", back_populates="user")

class UserVideo(Base):
    __tablename__ = 'interview_candidate_videos'

    userId = Column(Integer, ForeignKey('interview_candidates.id'), nullable=False)
    videoPath = Column(String, nullable=False)

    __table_args__ = (
        PrimaryKeyConstraint('userId', 'videoPath'),
    )

    user = relationship("User", back_populates="videos")
