"""
ThinkAloud.ai AI Stack — LLM Service
Async client for vLLM chat completions API.
"""
import logging
import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# Reusable client with connection pooling
_client: httpx.AsyncClient | None = None


async def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=60)
    return _client


async def chat_completion(
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 1024,
    stream: bool = False,
) -> dict:
    """
    Call vLLM chat completions. Returns the full response including usage stats.
    Thinking mode is disabled via chat_template_kwargs.
    """
    client = await get_client()

    try:
        response = await client.post(
            f"{settings.vllm_llm_url}/chat/completions",
            json={
                "model": settings.llm_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": stream,
                # Disable Qwen3 thinking mode for fast, direct responses
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        response.raise_for_status()
        data = response.json()

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})

        return {
            "content": content,
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
            "model": data.get("model", settings.llm_model),
        }

    except httpx.HTTPStatusError as e:
        logger.error(f"vLLM API error: {e.response.status_code} — {e.response.text}")
        raise
    except Exception as e:
        logger.error(f"LLM call failed: {e}", exc_info=True)
        raise
