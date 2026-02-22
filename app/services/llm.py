"""
ThinkAloud.ai AI Stack — LLM Service
Async client for vLLM chat completions with streaming support.
"""
import json
import logging
from collections.abc import AsyncGenerator

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# Reusable client with connection pooling
_client: httpx.AsyncClient | None = None


async def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10))
    return _client


def _build_payload(
    messages: list[dict],
    temperature: float,
    max_tokens: int,
    stream: bool,
) -> dict:
    """Build the vLLM request payload."""
    return {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
        # Disable Qwen3 thinking mode for fast, direct responses
        "chat_template_kwargs": {"enable_thinking": False},
    }


async def chat_completion(
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> dict:
    """
    Non-streaming chat completion. Returns the full response with usage stats.
    """
    client = await get_client()
    payload = _build_payload(messages, temperature, max_tokens, stream=False)

    try:
        response = await client.post(
            f"{settings.vllm_llm_url}/chat/completions",
            json=payload,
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


async def chat_completion_stream(
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> AsyncGenerator[str, None]:
    """
    Streaming chat completion. Yields SSE-formatted chunks as they arrive.
    Each chunk is a JSON string following the OpenAI streaming format.
    """
    client = await get_client()
    payload = _build_payload(messages, temperature, max_tokens, stream=True)

    try:
        async with client.stream(
            "POST",
            f"{settings.vllm_llm_url}/chat/completions",
            json=payload,
        ) as response:
            response.raise_for_status()

            async for line in response.aiter_lines():
                # SSE format: "data: {...}" or "data: [DONE]"
                if not line.startswith("data: "):
                    continue

                data_str = line[6:]  # Strip "data: " prefix

                if data_str.strip() == "[DONE]":
                    yield "data: [DONE]\n\n"
                    break

                try:
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content", "")

                    if content:
                        yield f"data: {json.dumps({'content': content})}\n\n"
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue

    except httpx.HTTPStatusError as e:
        logger.error(f"vLLM stream error: {e.response.status_code}")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    except Exception as e:
        logger.error(f"LLM stream failed: {e}", exc_info=True)
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
