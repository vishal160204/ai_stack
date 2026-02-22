FROM python:3.13-slim

WORKDIR /app

# Install uv for fast dependency management
RUN pip install --no-cache-dir uv

# Copy dependency files
COPY pyproject.toml .
COPY .python-version .

# Install dependencies
RUN uv sync --no-dev

# Copy source code
COPY app/ app/
COPY agent/ agent/
COPY main.py .

EXPOSE 9000

CMD ["uv", "run", "python", "main.py"]
