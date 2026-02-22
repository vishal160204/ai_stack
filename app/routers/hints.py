"""
ThinkAloud.ai — Hints Endpoint
Socratic hints that guide without spoiling.
"""
from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.auth import verify_api_key
from app.services.llm import chat_completion
from app.prompts.hints import build_hint_prompt

router = APIRouter()


class HintRequest(BaseModel):
    problem_title: str
    problem_description: str
    code: str
    language: str


class HintResponse(BaseModel):
    hint: str
    problem_title: str


@router.post("/hint", response_model=HintResponse)
async def get_hint(req: HintRequest, _: str = Depends(verify_api_key)):
    """
    Generate a single Socratic hint. Never reveals the solution.
    """
    messages = build_hint_prompt(
        problem_title=req.problem_title,
        problem_description=req.problem_description,
        code=req.code,
        language=req.language,
    )

    result = await chat_completion(messages=messages, temperature=0.6, max_tokens=256)

    return HintResponse(hint=result["content"], problem_title=req.problem_title)
