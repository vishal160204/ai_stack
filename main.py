"""
ThinkAloud.ai AI Stack — Entry Point
Starts the FastAPI gateway server.
"""
import uvicorn
from app.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        workers=2,
        log_level="info",
    )
