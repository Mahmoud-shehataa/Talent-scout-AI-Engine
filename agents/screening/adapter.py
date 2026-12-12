"""
adapter.py — Bridge between the ai_engine API contract and the screening pipeline.

Converts ResumeAnalyzeRequest → pipeline stages → ResumeAnalyzeResponse.
Stateless: no DB writes, no persistence.

This is a single-resume orchestrator (the server calls us once per item).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from agents.screening.ingest import IngestResult, download_and_extract, IngestError
from agents.screening.pipeline.agent import run_stage2
from agents.screening.pipeline.entity_extractor import extract_entities
from agents.screening.pipeline.experience_parser import parse_experience
from agents.screening.pipeline.jd_parser import parse_jd_with_llm
from agents.screening.pipeline.model import lexical_alignment_score, rank_resumes_stage1
from agents.screening.pipeline.scoring import (
    apply_role_profile,
    compute_final_score,
    load_config,
)
from agents.screening.pipeline.skill_extractor import SkillExtractor
from agents.screening.pipeline.utils import extract_emails, extract_phones

logger = logging.getLogger(__name__)

# Module-level singleton (constructed once, reused across requests)
_skill_extractor = SkillExtractor()


def _normalize_weights(weights: Dict[str, float], role_profile: Optional[str]) -> Dict[str, Any]:
    """
    Normalize server-provided weights to ensure they sum to 1.0.
    Returns a scoring config dict compatible with compute_final_score().
    """
    base = load_config()  # loads defaults from scoring.yaml

    semantic = float(weights.get("semantic_weight", 0.6))
    skills = float(weights.get("skills_weight", 0.25))
    experience = float(weights.get("experience_weight", 0.15))
    total = semantic + skills + experience

    resolved_config, _ = apply_role_profile(base, role_profile)

    # Apply user's weights after the role profile so they are not overwritten
    if total > 0:
        resolved_config["semantic_weight"] = semantic / total
        resolved_config["skills_weight"] = skills / total
        resolved_config["experience_weight"] = experience / total

    return resolved_config


def analyze_single_resume(
    run_id: str,
    item_id: str,
    resume_url: str,
    job_title: str,
    job_description: str,
    weights: Dict[str, float],
    role_profile: str = "custom",
) -> Dict[str, Any]:
    """
    Full single-resume screening pipeline.

    Returns a dict matching the ResumeAnalyzeResponse schema:
        extractedEmail, extractedPhone, semanticScore, skillsScore,
        experienceYears, experienceScore, finalScore, skills,
        aiStatus, aiSummary
    """
    try:
        return _run_pipeline(
            run_id=run_id,
            item_id=item_id,
            resume_url=resume_url,
            job_title=job_title,
            job_description=job_description,
            weights=weights,
            role_profile=role_profile,
        )
    except Exception as exc:
        logger.exception("Unhandled error in analyze_single_resume for item=%s", item_id)
        return _error_response(str(exc))


def _run_pipeline(
    run_id: str,
    item_id: str,
    resume_url: str,
    job_title: str,
    job_description: str,
    weights: Dict[str, float],
    role_profile: str = "custom",
) -> Dict[str, Any]:
    """Inner pipeline — raises on failure, caught by analyze_single_resume."""

    # ---- 1. Ingest: download PDF + extract text + contacts ----
    try:
        ingest = download_and_extract(resume_url)
    except IngestError as exc:
        return _error_response(str(exc), extracted_email=None, extracted_phone=None)

    resume_text = ingest.text

    # ---- 2. LLM JD parse (one Groq call per unique JD, cached) ----
    # Extracts required/preferred skills, seniority, and ideal resume summary.
    # Falls back gracefully — if LLM is unavailable, regex handles it below.
    parsed_jd = parse_jd_with_llm(job_title, job_description)
    llm_succeeded = parsed_jd.get("source") == "groq_llm"

    # ---- 3. Scoring config from server weights + auto-seniority ----
    # If the server sent role_profile="custom" and the LLM detected a seniority
    # level, use it to auto-select the right role profile (with proper experience
    # cap and weights). This fixes the 20-year-cap problem for most jobs.
    effective_role = role_profile
    if effective_role == "custom" and llm_succeeded and parsed_jd.get("seniority"):
        effective_role = parsed_jd["seniority"]
        logger.info("Auto-detected role profile from JD: %s", effective_role)

    config = _normalize_weights(weights, effective_role)

    # ---- 4. Stage 1: Semantic ranking ----
    # HyRe technique: if the LLM generated an ideal resume summary, use it as
    # the comparison target instead of the raw JD text. This bridges the style
    # gap between imperative JD language and narrative resume language, producing
    # higher and more accurate cosine similarities.
    semantic_query = job_description
    if llm_succeeded and parsed_jd.get("ideal_resume_summary"):
        semantic_query = parsed_jd["ideal_resume_summary"]
        logger.info("Using HyRe ideal resume for semantic comparison")

    stage1_ok = True
    try:
        stage1_results = rank_resumes_stage1(semantic_query, [resume_text])
        embedding_score_01 = float(stage1_results[0].get("score", 0.0)) if stage1_results else 0.0
    except Exception as exc:
        logger.warning("Stage1 ranking failed for item=%s: %s", item_id, exc)
        stage1_ok = False
        embedding_score_01 = 0.0

    # Lexical alignment always uses the raw JD (keyword overlap, not style).
    try:
        lexical_score_01 = lexical_alignment_score(job_description, resume_text)
    except Exception:
        lexical_score_01 = 0.0

    # Blend dense semantic + lexical requirement coverage for more realistic ranking.
    if stage1_ok:
        semantic_score_01 = max(0.0, min((0.82 * embedding_score_01) + (0.18 * lexical_score_01), 1.0))
    else:
        semantic_score_01 = lexical_score_01

    # ---- 5. Skill extraction ----
    # If the LLM successfully parsed the JD, use its required/preferred skill
    # classification. Otherwise fall back to the regex-based extract_job_profile.
    try:
        resume_skills = _skill_extractor.extract(resume_text)

        if llm_succeeded and (parsed_jd.get("required_skills") or parsed_jd.get("preferred_skills")):
            # LLM path: normalize LLM skill names to canonical names via the
            # skill extractor's alias dictionary, dropping unknown skills.
            llm_required_raw = parsed_jd.get("required_skills", [])
            llm_preferred_raw = parsed_jd.get("preferred_skills", [])

            llm_required = []
            for s in llm_required_raw:
                canon = _skill_extractor.normalize_skill(s)
                if canon and canon not in llm_required:
                    llm_required.append(canon)

            llm_preferred = []
            for s in llm_preferred_raw:
                canon = _skill_extractor.normalize_skill(s)
                if canon and canon not in llm_preferred and canon not in llm_required:
                    llm_preferred.append(canon)

            # Also detect skills via regex to catch anything the LLM missed
            jd_profile = _skill_extractor.extract_job_profile(job_description)
            regex_detected = set(jd_profile.detected)

            # Add regex-detected skills that the LLM didn't mention to preferred
            llm_known = set(llm_required) | set(llm_preferred)
            for s in regex_detected:
                if s not in llm_known:
                    llm_preferred.append(s)

            effective_required = llm_required
            effective_preferred = llm_preferred
            detected_in_jd = sorted(set(llm_required) | set(llm_preferred) | regex_detected)

            logger.info(
                "Using LLM skill classification: %d required, %d preferred (regex found %d total)",
                len(effective_required), len(effective_preferred), len(regex_detected),
            )
        else:
            # Regex fallback path (original behavior)
            jd_profile = _skill_extractor.extract_job_profile(job_description)
            effective_required = list(jd_profile.required)
            effective_preferred = list(jd_profile.preferred)
            detected_in_jd = list(jd_profile.detected)

        skill_match = _skill_extractor.match_skills(
            jd_required=effective_required,
            jd_preferred=effective_preferred,
            candidate=resume_skills,
        )
        found_combined = list(dict.fromkeys([*skill_match.present, *skill_match.preferred_present]))
        skills_data = {
            "found": found_combined,
            "missing": list(skill_match.missing),
            "match_rate": skill_match.match_rate,
            "required": list(skill_match.required),
            "preferred": list(skill_match.preferred),
            "preferredFound": list(skill_match.preferred_present),
            "preferredMissing": list(skill_match.preferred_missing),
            "detectedInJd": detected_in_jd,
        }
    except Exception as exc:
        logger.warning("Skill extraction failed for item=%s: %s", item_id, exc)
        skills_data = {
            "found": [],
            "missing": [],
            "match_rate": 0.0,
            "required": [],
            "preferred": [],
            "preferredFound": [],
            "preferredMissing": [],
            "detectedInJd": [],
        }
        skill_match = None

    # ---- 5. Experience parsing ----
    try:
        exp_result = parse_experience(resume_text)
        experience_data = {
            "years": exp_result["years"],
            "months": exp_result["months"],
            "method": exp_result["method"],
            "confidence": exp_result["confidence"],
        }
    except Exception as exc:
        logger.warning("Experience parsing failed for item=%s: %s", item_id, exc)
        experience_data = {"years": 0.0, "months": 0, "method": "none", "confidence": 0.0}

    # ---- 6. Build candidate dict for scoring ----
    candidate = {
        "score": semantic_score_01,  # 0..1
        "semantic_signals": {
            "embedding_score_01": round(embedding_score_01, 4),
            "lexical_score_01": round(lexical_score_01, 4),
            "hybrid_score_01": round(semantic_score_01, 4),
        },
        "resume_text": resume_text,
        "skills_match": skills_data,
        "experience": experience_data,
    }

    # ---- 7. Compute final weighted score ----
    try:
        scored = compute_final_score(candidate, config)
        candidate.update(scored)
    except Exception as exc:
        logger.warning("Scoring failed for item=%s: %s", item_id, exc)
        candidate["final_score"] = 0.0
        candidate["breakdown"] = {"semantic": 0.0, "skills": 0.0, "experience": 0.0}

    # ---- 8. Stage 2: Deterministic analysis + optional Groq polish ----
    try:
        stage2_out = run_stage2(job_description, resume_text, candidate)
    except Exception as exc:
        logger.warning("Stage2 failed for item=%s: %s", item_id, exc)
        stage2_out = {
            "summary": "Stage2 analysis unavailable.",
            "status": "Error",
            "rating": "Low",
            "pros": [],
            "cons": ["Stage2 processing failed."],
            "interview_questions": [],
            "explanation": f"Stage2 error: {str(exc)[:200]}",
        }

    # ---- 9. Entity extraction (optional, non-blocking) ----
    try:
        entities = extract_entities(resume_text)
        stage2_out["candidate_name"] = entities.get("candidate_name")
        stage2_out["recent_companies"] = entities.get("recent_companies", [])
    except Exception:
        pass  # NER is optional

    # ---- 10. Build response ----
    breakdown = candidate.get("breakdown", {})

    return {
        "extractedEmail": ingest.email,
        "extractedPhone": ingest.phone,
        "semanticScore": round(breakdown.get("semantic", semantic_score_01 * 100), 2),
        "skillsScore": round(breakdown.get("skills", skills_data.get("match_rate", 0.0)), 2),
        "experienceYears": int(max(0.0, float(experience_data.get("years", 0.0)))),
        "experienceScore": round(breakdown.get("experience", 0.0), 2),
        "finalScore": round(candidate.get("final_score", 0.0), 2),
        "skills": skills_data,
        "aiStatus": "ok",
        "aiSummary": stage2_out,
    }


def _error_response(
    reason: str,
    extracted_email: str | None = None,
    extracted_phone: str | None = None,
) -> Dict[str, Any]:
    """Build a failed response that still matches the expected schema."""
    return {
        "extractedEmail": extracted_email,
        "extractedPhone": extracted_phone,
        "semanticScore": None,
        "skillsScore": None,
        "experienceYears": None,
        "experienceScore": None,
        "finalScore": None,
        "skills": None,
        "aiStatus": "failed",
        "aiSummary": {"error": reason},
    }
