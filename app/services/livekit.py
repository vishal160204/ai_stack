"""
ThinkAloud.ai AI Stack — LiveKit Service
Room creation and token generation for voice interviews.
"""
import logging
from livekit import api

from app.config import settings

logger = logging.getLogger(__name__)


async def create_room(session_id: int, problem_context: str, user_id: int) -> dict:
    """Create a LiveKit room and generate a user token."""
    room_name = f"interview-{session_id}"

    # Create room
    room_service = api.RoomService(
        settings.livekit_url,
        settings.livekit_api_key,
        settings.livekit_api_secret,
    )

    room = await room_service.create_room(
        api.CreateRoomRequest(
            name=room_name,
            metadata=problem_context,
            empty_timeout=300,
            max_participants=2,
        )
    )

    # Generate user token
    token = api.AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
    token.with_identity(f"user-{user_id}")
    token.with_name(f"user-{user_id}")
    token.with_grants(
        api.VideoGrants(
            room_join=True,
            room=room_name,
        )
    )

    logger.info(f"Created room {room_name} for user {user_id}")

    return {
        "room_name": room.name,
        "room_sid": room.sid,
        "token": token.to_jwt(),
        "livekit_url": settings.livekit_url,
    }


async def delete_room(session_id: int) -> None:
    """Delete a LiveKit room."""
    try:
        room_service = api.RoomService(
            settings.livekit_url,
            settings.livekit_api_key,
            settings.livekit_api_secret,
        )
        await room_service.delete_room(
            api.DeleteRoomRequest(room=f"interview-{session_id}")
        )
        logger.info(f"Deleted room interview-{session_id}")
    except Exception as e:
        logger.warning(f"Failed to delete room interview-{session_id}: {e}")
