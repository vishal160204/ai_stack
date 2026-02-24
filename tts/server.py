"""
ThinkAloud.ai — Chatterbox TTS Service
Lightweight FastAPI server wrapping ResembleAI/chatterbox-turbo.
Exposes an OpenAI-compatible /v1/audio/speech endpoint.
"""
import io
import logging
import torch
import torchaudio
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chatterbox-tts")

app = FastAPI(title="Chatterbox TTS", version="1.0.0")

# Lazy-load model
_model = None


def get_model():
    global _model
    if _model is None:
        from chatterbox.tts import ChatterboxTTS

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading Chatterbox-Turbo model on {device}...")
        _model = ChatterboxTTS.from_pretrained(device=device)
        logger.info("Chatterbox-Turbo loaded!")
    return _model


class SpeechRequest(BaseModel):
    input: str
    voice: str = "default"
    model: str = "ResembleAI/chatterbox-turbo"
    response_format: str = "wav"


@app.post("/v1/audio/speech")
async def text_to_speech(req: SpeechRequest):
    """Generate speech from text. OpenAI-compatible endpoint."""
    try:
        model = get_model()
    except Exception as e:
        logger.error(f"Model load error: {e}", exc_info=True)
        return JSONResponse(status_code=503, content={"error": f"Model not ready: {e}"})

    try:
        wav = model.generate(req.input)

        # Convert to WAV bytes
        buf = io.BytesIO()
        torchaudio.save(buf, wav, model.sr, format="wav")
        buf.seek(0)

        logger.info(f"Generated {buf.getbuffer().nbytes} bytes of audio for: {req.input[:50]}...")

        return StreamingResponse(
            buf,
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=speech.wav"},
        )
    except Exception as e:
        logger.error(f"TTS generation error: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": f"TTS failed: {e}"})


@app.get("/health")
async def health():
    return {"status": "ok", "model": "ResembleAI/chatterbox-turbo"}


if __name__ == "__main__":
    import uvicorn

    # Pre-load model on startup
    logger.info("Pre-loading Chatterbox model...")
    try:
        get_model()
    except Exception as e:
        logger.warning(f"Model pre-load failed (will retry on first request): {e}")

    uvicorn.run(app, host="0.0.0.0", port=8002)
