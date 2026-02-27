"""
ThinkAloud.ai AI Stack — Configuration
All settings from environment variables.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    # vLLM endpoints
    vllm_llm_url: str = "http://localhost:8000/v1"
    vllm_stt_url: str = "http://localhost:8001/v1"
    vllm_tts_url: str = "http://localhost:8002/v1"

    # Model names
    llm_model: str = "Qwen/Qwen3.5-35B-A3B"
    stt_model: str = "mistralai/Voxtral-Mini-4B-Realtime-2602"
    tts_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

    # LiveKit
    livekit_url: str = "ws://localhost:7880"
    livekit_api_key: str = "thinkaloud_key"
    livekit_api_secret: str = "thinkaloud_secret_change_in_production"

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333

    # API Security
    api_key: str = "change-this-to-a-real-secret"

    # Server
    host: str = "0.0.0.0"
    port: int = 9000


settings = Settings()
