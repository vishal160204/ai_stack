"""
ThinkAloud.ai AI Stack — FastAPI Gateway
Self-hosted AI API running on MI300X.
"""
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("thinkaloudai-ai")

app = FastAPI(
    title="ThinkAloud.ai AI Stack",
    description="Self-hosted AI gateway — LLM, STT, TTS, Voice Agent",
    version="1.0.0",
)

# CORS — allow backend server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers (import after app creation to avoid circular imports)
from app.routers import chat, feedback, hints, voice, test  # noqa: E402

app.include_router(chat.router, prefix="/ai", tags=["chat"])
app.include_router(feedback.router, prefix="/ai", tags=["feedback"])
app.include_router(hints.router, prefix="/ai", tags=["hints"])
app.include_router(voice.router, prefix="/voice", tags=["voice"])
app.include_router(test.router, prefix="/test", tags=["test"])


@app.get("/health")
async def health():
    """Global health check."""
    return {"status": "ok", "service": "thinkaloudai-ai", "version": "1.0.0"}


@app.get("/ai/health")
async def ai_health():
    """Check if vLLM models are loaded and responding."""
    import httpx

    checks = {}
    for name, url in [
        ("llm", settings.vllm_llm_url),
        ("stt", settings.vllm_stt_url),
        ("tts", settings.vllm_tts_url),
    ]:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{url}/models")
                checks[name] = "ok" if r.status_code == 200 else "error"
        except Exception:
            checks[name] = "unreachable"

    return {"status": "ok", "models": checks}
