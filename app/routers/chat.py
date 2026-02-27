"""
ThinkAloud.ai — Chat Endpoint
Generic chat completion with optional streaming — replaces external LLM API keys.
"""
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.auth import verify_api_key
from app.services.llm import chat_completion, chat_completion_stream

router = APIRouter()


class ChatRequest(BaseModel):
    messages: list[dict] = Field(..., description="OpenAI-format messages")
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(1024, ge=1, le=8192)
    stream: bool = Field(True, description="Stream the response via SSE (default: on for low latency)")


class ChatResponse(BaseModel):
    content: str
    usage: dict
    model: str


@router.post("/chat")
async def chat(req: ChatRequest, _: str = Depends(verify_api_key)):
    """
    Generic chat completion using self-hosted Qwen3-32B.
    Set stream=true for Server-Sent Events streaming.
    """
    if req.stream:
        return StreamingResponse(
            chat_completion_stream(
                messages=req.messages,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    result = await chat_completion(
        messages=req.messages,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
    )
    return result
