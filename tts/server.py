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
from fastapi.responses import StreamingResponse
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

        logger.info("Loading Chatterbox-Turbo model...")
        _model = ChatterboxTTS.from_pretrained(
            "ResembleAI/chatterbox-turbo",
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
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
    model = get_model()

    try:
        wav = model.generate(req.input)

        # Convert to WAV bytes
        buf = io.BytesIO()
        torchaudio.save(buf, wav, model.sr, format="wav")
        buf.seek(0)

        return StreamingResponse(
            buf,
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=speech.wav"},
        )
    except Exception as e:
        logger.error(f"TTS error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "ok", "model": "ResembleAI/chatterbox-turbo"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8002)
