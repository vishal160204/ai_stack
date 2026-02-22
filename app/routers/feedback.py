"""
ThinkAloud.ai — Feedback Endpoint
Structured code review and scoring.
"""
import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.auth import verify_api_key
from app.services.llm import chat_completion
from app.prompts.feedback import build_feedback_prompt

logger = logging.getLogger(__name__)
router = APIRouter()


class FeedbackRequest(BaseModel):
    code: str
    language: str
    problem_title: str = "Unknown"
    problem_description: str = ""
    tests_passed: int = 0
    tests_total: int = 0


class FeedbackResponse(BaseModel):
    overall_score: int = Field(0, ge=0, le=10)
    time_complexity: str = ""
    space_complexity: str = ""
    strengths: list[str] = []
    weaknesses: list[str] = []
    suggestions: list[str] = []
    summary: str = ""


@router.post("/feedback", response_model=FeedbackResponse)
async def get_feedback(req: FeedbackRequest, _: str = Depends(verify_api_key)):
    """
    Analyze code and return structured feedback with scores.
    The LLM returns JSON which we parse and validate.
    """
    messages = build_feedback_prompt(
        code=req.code,
        language=req.language,
        problem_title=req.problem_title,
        problem_description=req.problem_description,
        tests_passed=req.tests_passed,
        tests_total=req.tests_total,
    )

    result = await chat_completion(messages=messages, temperature=0.3, max_tokens=1024)
    content = result["content"].strip()

    # Strip markdown code fences if present
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
    if content.endswith("```"):
        content = content[:-3]
    content = content.strip()

    try:
        feedback = json.loads(content)
        return FeedbackResponse(**feedback)
    except (json.JSONDecodeError, Exception) as e:
        logger.warning(f"Failed to parse LLM feedback JSON: {e}\nRaw: {content[:200]}")
        return FeedbackResponse(
            overall_score=5,
            summary=content[:500],
            strengths=["Code was submitted successfully"],
            weaknesses=["Automated analysis failed — please review manually"],
            suggestions=["Try resubmitting for a more detailed analysis"],
        )
