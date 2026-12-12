import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict,List, Optional

from fastapi import FastAPI, HTTPException, Security, Depends
from fastapi.security.api_key import APIKeyHeader
from starlette.status import HTTP_403_FORBIDDEN
from pydantic import BaseModel, Field

from agents.screening.adapter import analyze_single_resume

logger = logging.getLogger(__name__)

class WeightsPayload(BaseModel):
    semantic_weight: float = Field(0.6, ge=0)
    skills_weight: float = Field(0.25, ge=0)
    experience_weight: float = Field(0.15, ge=0)

class ResumeAnalyzeRequest(BaseModel):
    runId: str
    itemId: str
    resumeUrl: str
    jobTitle: str
    jobDescription: str
    roleProfile: str = "custom"
    weights: WeightsPayload = Field(default_factory=WeightsPayload)

class ResumeAnalyzeResponse(BaseModel):
    extractedEmail: str | None = None
    extractedPhone: str | None = None
    semanticScore: float | None = None
    skillsScore: float | None = None
    experienceYears: int | None = None
    experienceScore: float | None = None
    finalScore: float | None = None
    skills: Any = None
    aiStatus: str
    aiSummary: Dict[str, Any]

class AgentRunRequest(BaseModel):
    runId: str | None = None
    itemId: str | None = None
    payload: Dict[str, Any] = Field(default_factory=dict)

API_KEY_NAME = "X-Internal-Token"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

def get_internal_api_key(api_key_header: str = Security(api_key_header)):
    expected_key = os.getenv("INTERNAL_API_KEY", "")
    if not expected_key:
        logger.warning("INTERNAL_API_KEY is not set. Rejecting all authenticated requests.")
        raise HTTPException(
            status_code=HTTP_403_FORBIDDEN, detail="Internal API key not configured"
        )
    if api_key_header == expected_key:
        return api_key_header
    raise HTTPException(
        status_code=HTTP_403_FORBIDDEN, detail="Could not validate internal credentials"
    )

app = FastAPI(title="Talent Scout AI Engine API", version="1.0.0")

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ai_engine_api",
        "mode": "live",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

@app.post("/v1/resume/analyze", response_model=ResumeAnalyzeResponse, dependencies=[Depends(get_internal_api_key)])
def analyze_resume(payload: ResumeAnalyzeRequest):
    try:
        result = analyze_single_resume(
            run_id=payload.runId,
            item_id=payload.itemId,
            resume_url=payload.resumeUrl,
            job_title=payload.jobTitle,
            job_description=payload.jobDescription,
            role_profile=payload.roleProfile,
            weights={
                "semantic_weight": payload.weights.semantic_weight,
                "skills_weight": payload.weights.skills_weight,
                "experience_weight": payload.weights.experience_weight,
            },
        )
        return ResumeAnalyzeResponse(**result)
    except Exception as exc:
        logger.exception("Unexpected crash in /v1/resume/analyze")
        raise HTTPException(status_code=500, detail=str(exc)[:500])

@app.post("/v1/agents/{agent}/run")
def run_agent_placeholder(agent: str, request: AgentRunRequest):
    return {
        "agent": agent,
        "status": "placeholder",
        "message": "Agent endpoint scaffold is ready for future implementation.",
        "runId": request.runId,
        "itemId": request.itemId,
    }
