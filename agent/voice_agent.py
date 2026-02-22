"""
ThinkAloud.ai — Voice Interview Agent (Aria)
LiveKit agent that runs on MI300X alongside the AI gateway.

Usage: python -m agent.voice_agent start
"""
import os
import logging

from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.agents.llm import ChatContext
from livekit.plugins import silero, openai as lk_openai
from livekit.plugins.turn_detector import EOUModel

from app.config import settings
from app.prompts.interviewer import build_interviewer_prompt
from app.services.memory import get_user_memories

logger = logging.getLogger("voice-agent")


class InterviewerAgent(Agent):
    def __init__(self, instructions: str):
        super().__init__(instructions=instructions)


async def entrypoint(ctx: agents.JobContext):
    """Main entry point for the LiveKit voice agent."""
    await ctx.connect()

    # Extract metadata from room
    room_metadata = ctx.room.metadata or ""
    participant_identity = ""

    # Wait for the human participant to join
    for p in ctx.room.remote_participants.values():
        participant_identity = p.identity
        break
    if not participant_identity:
        p = await ctx.wait_for_participant()
        participant_identity = p.identity

    # Get user memories for personalization
    user_memories = await get_user_memories(participant_identity)

    # Build Aria's prompt
    instructions = build_interviewer_prompt(
        problem_context=room_metadata,
        user_memories=user_memories,
    )

    # Create the agent session
    session = AgentSession(
        stt=lk_openai.STT(
            model=settings.stt_model,
            base_url=settings.vllm_stt_url,
            api_key="not-needed",
        ),
        llm=lk_openai.LLM(
            model=settings.llm_model,
            base_url=settings.vllm_llm_url,
            api_key="not-needed",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        ),
        tts=lk_openai.TTS(
            model=settings.tts_model,
            base_url=settings.vllm_tts_url,
            api_key="not-needed",
        ),
        vad=silero.VAD.load(),
        turn_detection=EOUModel(),
    )

    # Start the interview agent
    await session.start(
        room=ctx.room,
        agent=InterviewerAgent(instructions=instructions),
    )

    logger.info(f"Aria started interview — room={ctx.room.name}, user={participant_identity}")


if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            api_key=settings.livekit_api_key,
            api_secret=settings.livekit_api_secret,
            ws_url=settings.livekit_url,
        )
    )
