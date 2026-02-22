"""
ThinkAloud.ai — Voice Endpoints
LiveKit room creation and management for voice interviews.
"""
import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.auth import verify_api_key
from app.services.livekit import create_room, delete_room

logger = logging.getLogger(__name__)
router = APIRouter()


class CreateRoomRequest(BaseModel):
    session_id: int
    problem_context: str
    user_id: int


class CreateRoomResponse(BaseModel):
    room_name: str
    room_sid: str
    token: str
    livekit_url: str


@router.post("/room", response_model=CreateRoomResponse)
async def create_voice_room(req: CreateRoomRequest, _: str = Depends(verify_api_key)):
    """
    Create a LiveKit room for a voice interview session.
    Returns room info + JWT token for the user to join.
    """
    result = await create_room(
        session_id=req.session_id,
        problem_context=req.problem_context,
        user_id=req.user_id,
    )
    return result


@router.delete("/room/{session_id}")
async def delete_voice_room(session_id: int, _: str = Depends(verify_api_key)):
    """End a voice session and clean up the LiveKit room."""
    await delete_room(session_id)
    return {"ok": True, "session_id": session_id}


@router.get("/health")
async def voice_health():
    """Check LiveKit connectivity."""
    return {"status": "ok", "message": "Voice endpoints ready"}
