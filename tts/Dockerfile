FROM rocm/pytorch:latest

WORKDIR /app

# Install chatterbox and serving deps
# Use --no-deps for chatterbox to avoid numpy version conflict,
# then install its actual deps separately
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn[standard] \
    torchaudio && \
    pip install --no-cache-dir chatterbox-tts

COPY server.py .

EXPOSE 8002

CMD ["python", "server.py"]
