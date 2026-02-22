"""
ThinkAloud.ai AI Stack — Mem0 Memory Service
Persistent memory for voice interview sessions.
All Mem0 calls are sync — wrapped in asyncio.to_thread to avoid blocking.
"""
import asyncio
import logging

from mem0 import Memory
from app.config import settings

logger = logging.getLogger(__name__)

# Mem0 config — uses local Qdrant + vLLM for embeddings
_mem0_config = {
    "llm": {
        "provider": "openai",
        "config": {
            "model": settings.llm_model,
            "api_key": "not-needed",
            "openai_base_url": settings.vllm_llm_url,
            "temperature": 0.1,
        },
    },
    "embedder": {
        "provider": "openai",
        "config": {
            "model": settings.llm_model,
            "api_key": "not-needed",
            "openai_base_url": settings.vllm_llm_url,
        },
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": settings.qdrant_host,
            "port": settings.qdrant_port,
            "collection_name": "thinkaloud_memories",
        },
    },
}

_memory: Memory | None = None


def _get_memory() -> Memory:
    """Lazy-init Memory to avoid import-time network calls."""
    global _memory
    if _memory is None:
        _memory = Memory.from_config(_mem0_config)
    return _memory


def _fetch_memories(user_id: str) -> str:
    """Sync helper — runs in thread pool."""
    mem = _get_memory()
    memories = mem.get_all(user_id=user_id)
    if not memories or not memories.get("results"):
        return ""
    lines = [m["memory"] for m in memories["results"][:10]]
    return "\n".join(f"- {m}" for m in lines)


def _save_memories(user_id: str, messages: list[dict]) -> None:
    """Sync helper — runs in thread pool."""
    mem = _get_memory()
    mem.add(messages, user_id=user_id)


async def get_user_memories(user_id: str) -> str:
    """Async wrapper — fetch past memories without blocking the event loop."""
    try:
        return await asyncio.to_thread(_fetch_memories, user_id)
    except Exception as e:
        logger.warning(f"Failed to fetch memories for {user_id}: {e}")
        return ""


async def save_memories(user_id: str, messages: list[dict]) -> None:
    """Async wrapper — save conversation memories without blocking the event loop."""
    try:
        await asyncio.to_thread(_save_memories, user_id, messages)
        logger.info(f"Saved memories for {user_id}")
    except Exception as e:
        logger.warning(f"Failed to save memories for {user_id}: {e}")
