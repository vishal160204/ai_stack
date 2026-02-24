FROM rocm/pytorch:latest

WORKDIR /app

# Install serving deps
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn[standard] \
    torchaudio \
    soundfile \
    conformer \
    s3tokenizer

# Install chatterbox with --no-deps to skip its broken numpy<1.26 constraint
# (numpy 1.25 can't build on Python 3.12, and chatterbox works fine with newer numpy)
RUN pip install --no-cache-dir --no-deps chatterbox-tts

COPY server.py .

EXPOSE 8002

CMD ["python", "server.py"]
