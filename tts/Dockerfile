FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    torch \
    torchaudio \
    fastapi \
    uvicorn[standard] \
    chatterbox-tts

COPY server.py .

EXPOSE 8002

CMD ["python", "server.py"]
