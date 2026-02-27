"""
ThinkAloud.ai — Test Endpoints
Quick curl-friendly endpoints to test LLM, STT, and TTS from the terminal.
No API key required for easy testing.

Usage:
  # LLM (streaming — prints tokens as they arrive)
  curl -N http://GPU_IP:9000/test/llm -H "Content-Type: application/json" \
    -d '{"text": "What is a binary tree?"}'

  # LLM (non-streaming JSON response)
  curl http://GPU_IP:9000/test/llm -H "Content-Type: application/json" \
    -d '{"text": "What is a binary tree?", "stream": false}'

  # TTS (generates audio file)
  curl -X POST http://GPU_IP:9000/test/tts -H "Content-Type: application/json" \
    -d '{"text": "Hello, I am Aria."}' -o speech.wav

  # STT (transcribes audio file)
  curl -X POST http://GPU_IP:9000/test/stt -F "file=@speech.wav"
"""
import io
import json
import time
import logging
import traceback

import httpx
from fastapi import APIRouter, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()


# ─── LLM Test ────────────────────────────────────────────────────────────────

class LLMTestRequest(BaseModel):
    text: str = Field(..., description="Text to send to the LLM")
    max_tokens: int = Field(200, ge=1, le=4096)
    stream: bool = Field(True, description="Stream response for lower latency")


@router.post("/llm")
async def test_llm(req: LLMTestRequest):
    """Quick LLM test — streams by default. Thinking mode off."""
    payload = {
        "model": settings.llm_model,
        "messages": [{"role": "user", "content": req.text}],
        "max_tokens": req.max_tokens,
        "temperature": 0.7,
        "stream": req.stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    if req.stream:
        async def _stream():
            start = time.time()
            tokens = 0
            try:
                async with httpx.AsyncClient(timeout=120) as client:
                    async with client.stream(
                        "POST",
                        f"{settings.vllm_llm_url}/chat/completions",
                        json=payload,
                    ) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            data_str = line[6:]
                            if data_str.strip() == "[DONE]":
                                elapsed = round(time.time() - start, 2)
                                tok_s = round(tokens / elapsed, 1) if elapsed > 0 else 0
                                yield f"\n\n[{tokens} tokens in {elapsed}s = {tok_s} tok/s]\n"
                                return
                            try:
                                chunk = json.loads(data_str)
                                content = chunk["choices"][0].get("delta", {}).get("content", "")
                                if content:
                                    tokens += 1
                                    yield content
                            except (json.JSONDecodeError, KeyError, IndexError):
                                continue
            except Exception as e:
                logger.error(f"LLM stream error: {e}", exc_info=True)
                yield f"\n\n[ERROR: {e}]\n"

        return StreamingResponse(
            _stream(),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Non-streaming fallback
    try:
        start = time.time()
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                f"{settings.vllm_llm_url}/chat/completions",
                json=payload,
            )
            r.raise_for_status()
            data = r.json()

        elapsed = round(time.time() - start, 2)
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        tokens = usage.get("completion_tokens", 0)
        tok_per_sec = round(tokens / elapsed, 1) if elapsed > 0 else 0

        return {
            "response": content,
            "latency_s": elapsed,
            "tokens": tokens,
            "tokens_per_sec": tok_per_sec,
            "model": data.get("model", settings.llm_model),
        }
    except Exception as e:
        logger.error(f"LLM error: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


# ─── TTS Test ────────────────────────────────────────────────────────────────

class TTSTestRequest(BaseModel):
    text: str = Field(..., description="Text to convert to speech")


@router.post("/tts")
async def test_tts(req: TTSTestRequest):
    """Generate speech from text. Returns WAV audio file."""
    start = time.time()

    try:
        tts_url = settings.vllm_tts_url.rstrip("/")
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                f"{tts_url}/v1/audio/speech",
                json={
                    "model": settings.tts_model,
                    "input": req.text,
                },
            )

            if r.status_code != 200:
                return JSONResponse(
                    status_code=r.status_code,
                    content={
                        "error": "TTS failed",
                        "detail": r.text[:500],
                        "latency_s": round(time.time() - start, 2),
                    },
                )

        elapsed = round(time.time() - start, 2)
        audio_bytes = r.content
        logger.info(f"TTS generated {len(audio_bytes)} bytes in {elapsed}s")

        return StreamingResponse(
            io.BytesIO(audio_bytes),
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=speech.wav",
                "X-Latency-Seconds": str(elapsed),
                "X-Audio-Size-Bytes": str(len(audio_bytes)),
            },
        )
    except Exception as e:
        logger.error(f"TTS error: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


# ─── STT Test ────────────────────────────────────────────────────────────────

@router.post("/stt")
async def test_stt(file: UploadFile = File(...)):
    """Transcribe an audio file. Returns text + latency."""
    start = time.time()

    try:
        audio_data = await file.read()
        logger.info(f"STT received {len(audio_data)} bytes ({file.filename})")

        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                f"{settings.vllm_stt_url}/audio/transcriptions",
                files={"file": (file.filename or "audio.wav", audio_data, file.content_type or "audio/wav")},
                data={"model": settings.stt_model},
            )

            if r.status_code != 200:
                return JSONResponse(
                    status_code=r.status_code,
                    content={
                        "error": "STT failed",
                        "detail": r.text[:500],
                        "latency_s": round(time.time() - start, 2),
                    },
                )

        elapsed = round(time.time() - start, 2)
        result = r.json()

        return {
            "transcription": result.get("text", ""),
            "latency_s": elapsed,
            "audio_size_bytes": len(audio_data),
            "model": settings.stt_model,
        }
    except Exception as e:
        logger.error(f"STT error: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


# ─── Full Pipeline Test ──────────────────────────────────────────────────────

class PipelineTestRequest(BaseModel):
    text: str = Field("What is quicksort?", description="Question to ask the LLM")


@router.post("/pipeline")
async def test_pipeline(req: PipelineTestRequest):
    """Full voice pipeline test: LLM → TTS → STT."""
    results = {}

    try:
        # Step 1: LLM
        start = time.time()
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                f"{settings.vllm_llm_url}/chat/completions",
                json={
                    "model": settings.llm_model,
                    "messages": [{"role": "user", "content": req.text}],
                    "max_tokens": 100,
                    "temperature": 0.7,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            r.raise_for_status()
            llm_text = r.json()["choices"][0]["message"]["content"]
        results["llm"] = {"text": llm_text, "latency_s": round(time.time() - start, 2)}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"LLM failed: {e}"})

    try:
        # Step 2: TTS
        start = time.time()
        tts_url = settings.vllm_tts_url.rstrip("/")
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                f"{tts_url}/v1/audio/speech",
                json={"model": settings.tts_model, "input": llm_text[:200]},
            )
            if r.status_code != 200:
                results["tts"] = {"error": r.text[:200], "latency_s": round(time.time() - start, 2)}
                results["stt"] = {"skipped": "TTS failed"}
                return results
        audio_bytes = r.content
        results["tts"] = {"audio_bytes": len(audio_bytes), "latency_s": round(time.time() - start, 2)}
    except Exception as e:
        results["tts"] = {"error": str(e)}
        results["stt"] = {"skipped": "TTS failed"}
        return results

    try:
        # Step 3: STT
        start = time.time()
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                f"{settings.vllm_stt_url}/audio/transcriptions",
                files={"file": ("speech.wav", audio_bytes, "audio/wav")},
                data={"model": settings.stt_model},
            )
            if r.status_code != 200:
                results["stt"] = {"error": r.text[:200], "latency_s": round(time.time() - start, 2)}
                return results
        results["stt"] = {
            "transcription": r.json().get("text", ""),
            "latency_s": round(time.time() - start, 2),
        }
    except Exception as e:
        results["stt"] = {"error": str(e)}

    return results
